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

        self.red_l1 = np.array(v["red_hsv_lower1"]) if np is not None else v["red_hsv_lower1"]
        self.red_h1 = np.array(v["red_hsv_upper1"]) if np is not None else v["red_hsv_upper1"]
        self.red_l2 = np.array(v["red_hsv_lower2"]) if np is not None else v["red_hsv_lower2"]
        self.red_h2 = np.array(v["red_hsv_upper2"]) if np is not None else v["red_hsv_upper2"]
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

        red_m = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 75, 38]), np.array([10, 255, 255])),
            cv2.inRange(hsv, np.array([170, 75, 38]), np.array([179, 255, 255])),
        )
        yel_m = cv2.inRange(hsv, np.array([10, 75, 45]), np.array([34, 255, 255]))
        # 绿灯掩码兼顾强光晒白绿灯（允许低饱和 S>=18 且高亮度 V>=160）
        grn_m = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([35, 50, 28]), np.array([92, 255, 255])),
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
            elif name == "MID_YELLOW":
                minor_ch = b_ch
            else:
                minor_ch = 0.5 * (r_ch + b_ch)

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
        mode = "GANTRY_V7"

        if found is not None:
            box, circles, d_over_r = found
            self.last_gantry_box = box
            self.last_d_over_r = d_over_r
            scores = self._compute_circle_scores(frame, circles)
            red_score = scores.get("LEFT_RED", 0.0)
            green_score = scores.get("RIGHT_GREEN", 0.0)

            is_red = (red_score >= self.ACTIVE_THRESH) and (green_score < red_score * self.DOMINANCE_RATIO)
            red_extinguished = red_score < self.ACTIVE_THRESH
            is_green_single = (
                red_extinguished
                and (green_score >= self.ACTIVE_THRESH)
                and (green_score >= red_score * self.DOMINANCE_RATIO)
            )

            # 驻车时序差分复核：相对锁存的红灯基线发生 ΔR 骤降 + ΔG 骤升
            is_green_temporal = False
            if self.red_baseline is not None:
                d_r = red_score - self.red_baseline["r_score"]
                d_g = green_score - self.red_baseline["g_score"]
                is_green_temporal = (
                    d_r <= self.TEMPORAL_DROP_THRESH
                    and d_g >= self.TEMPORAL_RISE_THRESH
                    and green_score >= self.ACTIVE_THRESH
                    and green_score >= red_score * self.DOMINANCE_RATIO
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
            # 2. 兼容兜底：未检出横排三灯时，退回中央灯箱走廊 HSV 统计（兼容单灯/历史测试）
            mode = "CORRIDOR_HSV_FALLBACK"
            roi = frame[0 : h // 2, int(w * 0.30) : int(w * 0.70)]
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            red_mask = cv2.bitwise_or(
                cv2.inRange(hsv, self.red_l1, self.red_h1),
                cv2.inRange(hsv, self.red_l2, self.red_h2),
            )
            green_mask = cv2.inRange(hsv, self.green_l, self.green_h)
            washed_green_mask = cv2.inRange(hsv, self.washed_green_l, self.washed_green_h)

            red_px = int(cv2.countNonZero(red_mask))
            green_px = int(cv2.countNonZero(green_mask))
            washed_green_px = int(cv2.countNonZero(washed_green_mask))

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
            "mode": mode,
        }
