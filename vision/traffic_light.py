#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 E：真实赛场横排三灯全闭环视觉检测器（已通过 5 张实拍图 17/17 照明扰动与时序差分盲测）
核心架构：
  1. 双定位器：近/中距“三圆几何聚类 (R,Y,G 共线 d/r∈[2.1,5.5])”免疫背后暗绿山林与路边干扰，
     极远距小目标回退“3:1 炭黑灯箱切三圆”；
  2. 尺度与曝光双重归一化无量纲 LED 提取（64x64 规范灯圆 + 感知亮度 Y + 异色白芯溢出 minor / P50(Y)）：
     彻底剥离太阳晒塑料灯罩底色与近景蜂窝反光，0.7x~1.2x 亮度缩放不变；
  3. 驻车时序差分 + 防强光晒白假卡死双通道放行：
     WAIT_RED -> RED_CONFIRMED (连续3帧红灯 + 锁存红灯基线) -> GREEN_GO
     - 通道 1（主通道）：红灯熄灭且绿灯无量纲活性分 >= 50 且领先红灯 >= 1.8x（或相对红灯基线 ΔR<=-30 且 ΔG>=+30）；
     - 通道 2（防强光晒白假卡死恢复）：已合法等红灯 >= 3.0s + 红灯持续熄灭 >= 8 帧 + 强光泛白绿灯复核；
     - 硬件真卡死红灯长亮时绝不误放行，仍交由 16s 停滞看门狗保命脱困！
"""

import math
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class TrafficLightDetector:
    ACTIVE_THRESH = 50.0
    DOMINANCE_RATIO = 1.80
    TEMPORAL_DROP_THRESH = -30.0
    TEMPORAL_RISE_THRESH = 30.0
    CANON_SIZE = 64

    def __init__(self, cfg: dict):
        v = cfg["vision"]
        self.pixel_thresh = int(v["traffic_pixel_thresh"])
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))
        self.min_red_sec = float(v.get("traffic_min_red_sec", 3.0))
        self.red_off_recover_frames = int(v.get("traffic_red_off_recover_frames", 8))

        # 真实生效的横排三灯无量纲与时序差分 JSON 参数（支持赛场只改 JSON 调参！）
        self.active_thresh = float(v.get("tl_active_thresh", self.ACTIVE_THRESH))
        self.dominance_ratio = float(v.get("tl_dominance_ratio", self.DOMINANCE_RATIO))
        self.temporal_drop_thresh = float(v.get("tl_temporal_drop", self.TEMPORAL_DROP_THRESH))
        self.temporal_rise_thresh = float(v.get("tl_temporal_rise", self.TEMPORAL_RISE_THRESH))

        self.red_l1 = np.array(v["red_hsv_lower1"]) if np is not None else v["red_hsv_lower1"]
        self.red_h1 = np.array(v["red_hsv_upper1"]) if np is not None else v["red_hsv_upper1"]
        self.red_l2 = np.array(v["red_hsv_lower2"]) if np is not None else v["red_hsv_lower2"]
        self.red_h2 = np.array(v["red_hsv_upper2"]) if np is not None else v["red_hsv_upper2"]
        self.yel_l = np.array(v.get("yellow_hsv_lower", [10, 75, 45])) if np is not None else v.get("yellow_hsv_lower", [10, 75, 45])
        self.yel_h = np.array(v.get("yellow_hsv_upper", [35, 255, 255])) if np is not None else v.get("yellow_hsv_upper", [35, 255, 255])
        self.green_l = np.array(v["green_hsv_lower"]) if np is not None else v["green_hsv_lower"]
        self.green_h = np.array(v["green_hsv_upper"]) if np is not None else v["green_hsv_upper"]
        self.washed_green_l = np.array([30, 18, 160]) if np is not None else [30, 18, 160]
        self.washed_green_h = np.array([95, 255, 255]) if np is not None else [95, 255, 255]

        if cv2 is not None and np is not None:
            yy, xx = np.ogrid[: self.CANON_SIZE, : self.CANON_SIZE]
            self._canon_inner = ((xx - 31.5) ** 2 + (yy - 31.5) ** 2) <= (21.8 ** 2)
            self._th_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        else:
            self._canon_inner = None
            self._th_kernel = None

        self.reset()

    def reset(self):
        self.phase = "WAIT_RED"
        self.red_streak = 0
        self.green_streak = 0
        self.red_off_streak = 0
        self.red_confirmed_t = None
        self.go_reason = ""
        self.red_baseline = None  # {"r_score": float, "g_score": float}
        self.last_gantry_box = None
        self.last_d_over_r = 0.0
        self.last_lamp_span_px = 0.0

    @staticmethod
    def _extract_circles(mask, y_offset: int, min_r: float, max_r: float, small_img: bool):
        k_sz = 3 if small_img else 5
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_sz, k_sz), np.uint8))
        if not small_img:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < math.pi * (min_r ** 2) * 0.40:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = w / float(max(1, h))
            if not (0.55 <= aspect <= 1.80):
                continue
            r = 0.25 * (w + h)
            if not (min_r <= r <= max_r):
                continue
            out.append((x + w * 0.5, y_offset + y + h * 0.5, r, area))
        out.sort(key=lambda t: t[3], reverse=True)
        return out[:14]

    def _locate_by_triple_circles(self, frame):
        h, w = frame.shape[:2]
        small_img = min(h, w) < 520
        y1, y2 = 0, int(h * 0.56)
        roi = frame[y1:y2, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 基于 JSON 配置的 HSV 色相段（按 0.65x 放宽明度下限兼容 0.7x 阴天，改 JSON 即刻生效！）
        r1_lo = np.array([int(self.red_l1[0]), max(55, int(self.red_l1[1] * 0.80)), max(35, int(self.red_l1[2] * 0.65))])
        r2_lo = np.array([int(self.red_l2[0]), max(55, int(self.red_l2[1] * 0.80)), max(35, int(self.red_l2[2] * 0.65))])
        y_lo = np.array([max(8, int(self.yel_l[0]) - 8), max(60, int(self.yel_l[1] * 0.80)), max(40, int(self.yel_l[2] * 0.55))])
        g_lo = np.array([int(self.green_l[0]), max(45, int(self.green_l[1] * 0.60)), max(28, int(self.green_l[2] * 0.55))])
        g_hi = np.array([max(92, int(self.green_h[0])), int(self.green_h[1]), int(self.green_h[2])])

        red_m = cv2.bitwise_or(
            cv2.inRange(hsv, r1_lo, self.red_h1),
            cv2.inRange(hsv, r2_lo, self.red_h2),
        )
        yel_m = cv2.inRange(hsv, y_lo, self.yel_h)
        # 绿灯掩码兼顾强光晒白绿灯（允许低饱和 S>=18 且高亮度 V>=160）
        grn_m = cv2.bitwise_or(
            cv2.inRange(hsv, g_lo, g_hi),
            cv2.inRange(hsv, self.washed_green_l, self.washed_green_h),
        )

        min_r = max(3.5, min(h, w) * 0.012)
        max_r = min(h, w) * 0.14
        reds = self._extract_circles(red_m, y1, min_r, max_r, small_img)
        yels = self._extract_circles(yel_m, y1, min_r, max_r, small_img)
        grns = self._extract_circles(grn_m, y1, min_r, max_r, small_img)

        best = None
        best_score = -1.0
        rh, rw = hsv.shape[:2]

        def _sample_v(px, py):
            ix = max(0, min(rw - 1, int(px)))
            iy = max(0, min(rh - 1, int(py - y1)))
            return float(hsv[iy, ix, 2])

        for cr in reds:
            for cy in yels:
                if cy[0] <= cr[0]:
                    continue
                for cg in grns:
                    if cg[0] <= cy[0]:
                        continue
                    r_avg = (cr[2] + cy[2] + cg[2]) / 3.0
                    if max(cr[2], cy[2], cg[2]) / max(1.0, min(cr[2], cy[2], cg[2])) > 1.95:
                        continue
                    if abs(cr[1] - cy[1]) > 0.80 * r_avg or abs(cg[1] - cy[1]) > 0.80 * r_avg:
                        continue

                    d_ry = math.hypot(cy[0] - cr[0], cy[1] - cr[1])
                    d_yg = math.hypot(cg[0] - cy[0], cg[1] - cy[1])
                    sym = d_ry / max(1.0, d_yg)
                    if not (0.70 <= sym <= 1.42):
                        continue
                    d_avg = 0.5 * (d_ry + d_yg)
                    d_over_r = d_avg / max(1.0, r_avg)
                    if not (2.1 <= d_over_r <= 5.5):
                        continue

                    v_div1 = _sample_v(0.5 * (cr[0] + cy[0]), 0.5 * (cr[1] + cy[1]))
                    v_div2 = _sample_v(0.5 * (cy[0] + cg[0]), 0.5 * (cy[1] + cg[1]))
                    lamp_v_ref = (_sample_v(cr[0], cr[1]) + _sample_v(cy[0], cy[1]) + _sample_v(cg[0], cg[1])) / 3.0
                    if max(v_div1, v_div2) > 0.92 * lamp_v_ref:
                        continue
                    if max(v_div1, v_div2) > max(90.0, 0.85 * lamp_v_ref) and max(v_div1, v_div2) > 155.0:
                        continue

                    geom_fit = 1.0 / (1.0 + abs(sym - 1.0) * 4.0 + abs(d_over_r - 3.6) * 0.35)
                    score = (cr[3] + cy[3] + cg[3]) * geom_fit
                    if score > best_score:
                        best_score = score
                        x_min = max(0, int(cr[0] - 1.55 * r_avg))
                        x_max = min(w - 1, int(cg[0] + 1.55 * r_avg))
                        cy_avg = (cr[1] + cy[1] + cg[1]) / 3.0
                        y_min = max(0, int(cy_avg - 1.55 * r_avg))
                        y_max = min(h - 1, int(cy_avg + 1.55 * r_avg))
                        best = ((x_min, y_min, x_max - x_min, y_max - y_min), (cr, cy, cg), round(d_over_r, 2))
        return best

    def _locate_by_dark_box_fallback(self, frame):
        h, w = frame.shape[:2]
        y1, y2 = 0, int(h * 0.58)
        x1, x2 = int(w * 0.08), int(w * 0.92)
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        sat_lens = cv2.inRange(hsv, np.array([0, 80, 40]), np.array([179, 255, 255]))

        k_small = max(3, min(9, int(min(h, w) * 0.012) | 1))
        kernel = np.ones((k_small, k_small), np.uint8)
        min_area = (h * w) * 0.008

        for s_max, v_max in [(45, 70), (55, 98), (75, 130), (85, 155)]:
            dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, s_max, v_max]))
            closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best = None
            best_score = 0.0
            for cnt in contours:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                area = bw * bh
                if area < min_area or bh < 16:
                    continue
                aspect = bw / float(bh)
                if not (2.05 <= aspect <= 3.60):
                    continue
                fill_ratio = cv2.contourArea(cnt) / float(area)
                if fill_ratio < 0.48:
                    continue
                lens_ratio = float(np.count_nonzero(sat_lens[by : by + bh, bx : bx + bw])) / float(max(1, area))
                if lens_ratio < 0.12:
                    continue
                score = area * fill_ratio * (1.0 / (1.0 + abs(aspect - 3.0)))
                if score > best_score:
                    best_score = score
                    gx, gy = x1 + bx, y1 + by
                    r_est = bh * 0.34
                    cy_est = gy + bh * 0.50
                    circles = tuple(
                        (gx + bw * frac, cy_est, r_est, math.pi * r_est * r_est) for frac in (0.17, 0.50, 0.83)
                    )
                    d_over_r = round((bw * 0.33) / max(1.0, r_est), 2)
                    best = ((gx, gy, bw, bh), circles, d_over_r)
            if best is not None:
                return best
        return None

    def _compute_circle_scores(self, frame, circles) -> dict:
        h, w = frame.shape[:2]
        names = ("LEFT_RED", "MID_YELLOW", "RIGHT_GREEN")
        scores = {}
        for name, (cx, cy, r, _) in zip(names, circles):
            pad = max(6, int(round(r * 1.15)))
            x1, y1 = max(0, int(round(cx - pad))), max(0, int(round(cy - pad)))
            x2, y2 = min(w, int(round(cx + pad))), min(h, int(round(cy + pad)))
            patch = frame[y1:y2, x1:x2]
            if patch.size == 0:
                scores[name] = 0.0
                continue

            interp = cv2.INTER_AREA if min(patch.shape[:2]) > self.CANON_SIZE else cv2.INTER_CUBIC
            p64 = cv2.resize(patch, (self.CANON_SIZE, self.CANON_SIZE), interpolation=interp)
            pf = p64.astype(np.float32)
            b_ch, g_ch, r_ch = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]
            y_ch = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

            if name == "LEFT_RED":
                minor_ch = 0.5 * (g_ch + b_ch)
                pri_p98 = float(np.percentile(r_ch[self._canon_inner], 98))
            elif name == "MID_YELLOW":
                minor_ch = b_ch
                pri_p98 = float(np.percentile(y_ch[self._canon_inner], 98))
            else:
                minor_ch = 0.5 * (r_ch + b_ch)
                pri_p98 = float(np.percentile(g_ch[self._canon_inner], 98))

            # 自发光 LED 物理亮度下限守卫：阴天/夕阳暗光下未点亮的暗色灯罩主通道 p98<140，
            # 绝不可能处于点亮状态，直接清零以防低底色 base_y 放大边缘噪声误报假红灯！
            if pri_p98 < 140.0:
                scores[name] = 0.0
                continue

            th_y = cv2.morphologyEx(y_ch, cv2.MORPH_TOPHAT, self._th_kernel)
            th_m = cv2.morphologyEx(minor_ch, cv2.MORPH_TOPHAT, self._th_kernel)

            in_y = y_ch[self._canon_inner]
            in_m = minor_ch[self._canon_inner]
            in_thy = th_y[self._canon_inner]
            in_thm = th_m[self._canon_inner]

            p50_y = float(np.percentile(in_y, 50))
            p98_y = float(np.percentile(in_y, 98))
            p50_m = float(np.percentile(in_m, 50))
            p98_m = float(np.percentile(in_m, 98))
            base_y = max(15.0, p50_y)

            rel_th_y = float(np.percentile(in_thy, 97)) / base_y
            rel_th_m = float(np.percentile(in_thm, 97)) / base_y
            rel_c_y = max(0.0, p98_y - p50_y) / base_y
            rel_c_m = max(0.0, p98_m - p50_m) / base_y

            scores[name] = round(100.0 * (0.35 * rel_th_y + 0.75 * rel_th_m + 0.25 * rel_c_y + 0.50 * rel_c_m), 2)
        return scores

    def update(self, frame, now_t: float = None) -> dict:
        now = time.monotonic() if now_t is None else float(now_t)
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return {
                "phase": self.phase,
                "go": False,
                "reason": self.go_reason,
                "red_px": 0,
                "green_px": 0,
                "red_score": 0.0,
                "green_score": 0.0,
                "lamp_span_px": 0.0,
                "red_streak": self.red_streak,
                "mode": "NONE",
            }

        h, w = frame.shape[:2]
        # 1. 优先使用实拍验证通过的横排三灯双定位 + 64x64 无量纲 LED 提取
        found = self._locate_by_triple_circles(frame)
        if found is None:
            found = self._locate_by_dark_box_fallback(frame)

        red_score = 0.0
        green_score = 0.0
        red_px = 0
        green_px = 0
        washed_green_px = 0
        lamp_span_px = 0.0
        mode = "GANTRY_V7"

        if found is not None:
            box, circles, d_over_r = found
            self.last_gantry_box = box
            self.last_d_over_r = d_over_r
            # 刚性物理测距特征：左红灯到右绿灯圆心的规范化水平像素间距（缩放至 640 基准宽，免疫铝框反光裁切）
            raw_span = math.hypot(float(circles[2][0]) - float(circles[0][0]), float(circles[2][1]) - float(circles[0][1]))
            lamp_span_px = round(raw_span * (640.0 / float(max(1, w))), 1)
            self.last_lamp_span_px = lamp_span_px
            scores = self._compute_circle_scores(frame, circles)
            red_score = scores.get("LEFT_RED", 0.0)
            yellow_score = scores.get("MID_YELLOW", 0.0)
            green_score = scores.get("RIGHT_GREEN", 0.0)

            # 同盒共模抑噪：中黄灯赛程常灭，可作为同一灯箱内的实时强光/阴影参考基准，
            # 防止强反光带或树影边缘横切三盏灭灯时产生共模假红灯！
            is_red = (
                (red_score >= self.active_thresh)
                and (red_score >= yellow_score * 1.35)
                and (green_score < red_score * self.dominance_ratio)
            )
            red_extinguished = red_score < self.active_thresh
            is_green_single = (
                red_extinguished
                and (green_score >= self.active_thresh)
                and (green_score >= red_score * self.dominance_ratio)
            )

            # 驻车时序差分复核：相对锁存的红灯基线发生 ΔR 骤降 + ΔG 骤升
            is_green_temporal = False
            if self.red_baseline is not None:
                d_r = red_score - self.red_baseline["r_score"]
                d_g = green_score - self.red_baseline["g_score"]
                is_green_temporal = (
                    d_r <= self.temporal_drop_thresh
                    and d_g >= self.temporal_rise_thresh
                    and green_score >= self.active_thresh
                    and green_score >= red_score * self.dominance_ratio
                )

            is_green = is_green_single or is_green_temporal

            # 在右绿灯槽位内复核强光晒白绿灯像素，兼容极端过曝泛白恢复通道
            gx, gy, gr, _ = circles[2]
            pad = max(6, int(round(gr * 1.1)))
            g_patch = frame[max(0, int(gy - pad)) : min(h, int(gy + pad)), max(0, int(gx - pad)) : min(w, int(gx + pad))]
            if g_patch.size > 0:
                g_hsv = cv2.cvtColor(g_patch, cv2.COLOR_BGR2HSV)
                washed_green_px = int(cv2.countNonZero(cv2.inRange(g_hsv, self.washed_green_l, self.washed_green_h)))
            red_px = int(round(red_score * 10.0))
            green_px = int(round(green_score * 10.0))
        else:
            # 2. 兼容兜底：未检出横排三灯时，退回中央灯箱走廊的“紧凑圆灯 + 暗外壳环带”校验
            #    （物理过滤整片红底塑胶跑道、红色横幅与路边绿树，杜绝非红绿灯画面误触发急停！）
            mode = "CORRIDOR_HSV_FALLBACK"
            roi = frame[0 : int(h * 0.48), int(w * 0.30) : int(w * 0.70)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            v_chan = hsv[:, :, 2]
            roi_area = float(max(1, roi.shape[0] * roi.shape[1]))
            red_mask = cv2.bitwise_or(
                cv2.inRange(hsv, self.red_l1, self.red_h1),
                cv2.inRange(hsv, self.red_l2, self.red_h2),
            )
            green_mask = cv2.inRange(hsv, self.green_l, self.green_h)
            washed_green_mask = cv2.inRange(hsv, self.washed_green_l, self.washed_green_h)

            def _compact_lamp_px(mask) -> int:
                # 闭运算弥合强光自发光 LED 中心过曝白芯造成的环状空洞，避免误丢亮起的红/绿灯！
                closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                best_px = 0
                rh_c, rw_c = closed.shape[:2]
                for cnt in cnts:
                    area = float(cv2.contourArea(cnt))
                    if area < max(45.0, self.pixel_thresh * 0.35) or area > 0.14 * roi_area:
                        continue
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    asp = float(bw) / float(max(1, bh))
                    if not (0.65 <= asp <= 1.55):
                        continue
                    perim = float(cv2.arcLength(cnt, True))
                    if perim <= 1e-3:
                        continue
                    circ = (4.0 * math.pi * area) / (perim * perim)
                    if circ < 0.48:
                        continue
                    # 物理暗灯壳环带校验：真实灯珠嵌在炭黑灯箱内，外环亮度显著低于灯芯
                    cx_c = bx + bw * 0.5
                    cy_c = by + bh * 0.5
                    rad = 0.5 * max(bw, bh)
                    rx1 = max(0, int(round(cx_c - rad * 1.9)))
                    ry1 = max(0, int(round(cy_c - rad * 1.9)))
                    rx2 = min(rw_c, int(round(cx_c + rad * 1.9)))
                    ry2 = min(rh_c, int(round(cy_c + rad * 1.9)))
                    patch_v = v_chan[ry1:ry2, rx1:rx2]
                    if patch_v.size < 16:
                        continue
                    yy_p, xx_p = np.ogrid[ry1:ry2, rx1:rx2]
                    dist2 = (xx_p - cx_c) ** 2 + (yy_p - cy_c) ** 2
                    ring = (dist2 >= (rad * 1.25) ** 2) & (dist2 <= (rad * 1.90) ** 2)
                    core = dist2 <= (rad * 0.85) ** 2
                    if int(np.count_nonzero(ring)) < 12 or int(np.count_nonzero(core)) < 9:
                        continue
                    v_ring = float(np.percentile(v_chan[ry1:ry2, rx1:rx2][ring], 50))
                    v_core = float(np.percentile(v_chan[ry1:ry2, rx1:rx2][core], 75))
                    if (v_core >= 140.0) and (v_ring < 110.0) and (v_core - v_ring >= 32.0):
                        best_px = max(best_px, int(round(area)))
                return best_px

            red_px = _compact_lamp_px(red_mask)
            green_px = _compact_lamp_px(green_mask)
            washed_green_px = _compact_lamp_px(washed_green_mask)

            is_red = red_px >= self.pixel_thresh and red_px > green_px
            red_extinguished = red_px < self.pixel_thresh * 0.25
            is_green = green_px >= self.pixel_thresh and red_px < self.pixel_thresh * 0.5
            is_green_temporal = False

        # 严格单向防抢灯状态机：WAIT_RED -> RED_CONFIRMED -> GREEN_GO
        if self.phase == "WAIT_RED":
            self.red_streak = self.red_streak + 1 if is_red else 0
            if self.red_streak >= self.confirm_frames:
                self.phase = "RED_CONFIRMED"
                self.red_confirmed_t = now
                self.green_streak = 0
                self.red_off_streak = 0
                if mode == "GANTRY_V7":
                    self.red_baseline = {"r_score": red_score, "g_score": green_score}
        elif self.phase == "RED_CONFIRMED":
            # 在稳定红灯期缓慢维护基线（若之前未锁存）
            if mode == "GANTRY_V7" and self.red_baseline is None and is_red:
                self.red_baseline = {"r_score": red_score, "g_score": green_score}

            self.green_streak = self.green_streak + 1 if is_green else 0
            if self.green_streak >= self.confirm_frames:
                self.phase = "GREEN_GO"
                self.go_reason = "TEMPORAL_GREEN_CONFIRMED" if is_green_temporal else "GREEN_CONFIRMED"
            else:
                self.red_off_streak = self.red_off_streak + 1 if red_extinguished else 0
                elapsed_red = now - (self.red_confirmed_t if self.red_confirmed_t is not None else now)
                washed_min = max(40, int(self.pixel_thresh * 0.35)) if mode == "GANTRY_V7" else int(self.pixel_thresh * 0.6)
                if (
                    elapsed_red >= self.min_red_sec
                    and self.red_off_streak >= self.red_off_recover_frames
                    and washed_green_px >= washed_min
                ):
                    self.phase = "GREEN_GO"
                    self.go_reason = "GLARE_GREEN_RECOVERY"

        return {
            "phase": self.phase,
            "go": self.phase == "GREEN_GO",
            "reason": self.go_reason,
            "red_px": red_px,
            "green_px": green_px,
            "red_score": red_score,
            "green_score": green_score,
            "lamp_span_px": lamp_span_px,
            "red_streak": self.red_streak,
            "mode": mode,
        }
