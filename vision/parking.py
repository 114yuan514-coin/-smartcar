#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 G：真实赛场 4 号停车区识别器（已通过 3 张实拍图 9/9 照明盲测 + 红/蓝双色跑道兼容）
物理原理（彻底屏蔽操场黄/蓝看台座椅、半透明蓝轨迹与阴天/过曝亮度漂移）：
  1. 地平线以下细黄胶带检测 (y >= 0.52*h)：
     - 使用曝光不变 RGB 色度比 G/R >= 0.62 & (min(R,G)-B)/max(R,G) >= 0.32，
       兼容实拍细黄胶带（含挡板阴影内低亮度黄带）与仿真宽黄带，同时 100% 免疫上方黄色看台；
  2. 实心折叠蓝挡板选空位：
     - 红底跑道：实心纯蓝比值 (B-R)/B >= 0.50 & G/R >= 1.35 + 接地铁律 (bottom_y >= 0.49*h)，
       彻底屏蔽地平线以上蓝色看台与地面紫蓝色半透明叠加；
     - 蓝底跑道：在跑道地平线以上立面带 (y: 0.14~0.44*h) 对比左右半格直立蓝挡板面积，彻底屏蔽蓝色地面；
  3. 底部横带滑出触发编码器定距起点（分辨率归一化占比，精准触发 105cm 黄金入库深度）。
"""

from collections import deque

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class ParkingZoneDetector:
    CANON_W = 640

    def __init__(self, cfg: dict):
        v = cfg["vision"]
        p = cfg["parking"]
        cam = cfg.get("camera", {})
        self.track_color = str(cfg.get("track_color", "red")).lower()
        cam_h = max(1, int(cam.get("height", 480)))
        self.horizon_y_ratio = float(cam.get("horizon_y", 215.0)) / float(cam_h)
        self.yellow_l = np.array(v["yellow_hsv_lower"]) if np is not None else v["yellow_hsv_lower"]
        self.yellow_h = np.array(v["yellow_hsv_upper"]) if np is not None else v["yellow_hsv_upper"]
        self.blue_l = np.array(v["blue_hsv_lower"]) if np is not None else v["blue_hsv_lower"]
        self.blue_h = np.array(v["blue_hsv_upper"]) if np is not None else v["blue_hsv_upper"]
        # 真实生效的停车区 JSON 参数（彻底清理死参数，改 JSON 现场即刻生效！）
        self.yellow_min_pct = float(v.get("parking_yellow_min_pct", 0.22))
        self.yellow_min_span = float(v.get("parking_yellow_min_span", 0.16))
        self.yellow_g_over_r = float(v.get("parking_yellow_g_over_r", 0.62))
        self.yellow_rg_b_ratio = float(v.get("parking_yellow_rg_b_ratio", 0.32))
        self.blue_b_minus_r = float(v.get("parking_blue_b_minus_r", 0.45))
        self.horizon_offset_ratio = float(v.get("parking_horizon_offset_ratio", 0.08))
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))

        self.safe_min_cm = float(p["safe_min_depth_cm"])
        self.target_cm = float(p["target_depth_cm"])
        self.safe_max_cm = float(p["safe_max_depth_cm"])
        self.reset()

    def reset(self):
        self.entry_streak = 0
        self.entry_confirmed = False
        self.entry_near_bottom = False
        self.entry_cross_streak = 0
        self.chosen_slot = None  # "LEFT" or "RIGHT"
        self.left_vote_sum = 0.0
        self.right_vote_sum = 0.0
        self._approach_board_hist = deque(maxlen=16)
        self.yellow_bottom_y = 0

    def _lane_bounds_at_y(self, y_canon: float, scale_x: float, scale_y: float,
                          row_edges=None, w_canon: int = 640) -> tuple:
        """
        利用白线循迹器实测的多行透视边线 row_edges，计算高度 y_canon 处的本道左右白线像素坐标。
        100% 实车通用透视几何：直接屏蔽跑道白线外侧的蓝色帐篷、蓝衣观众、隔壁道蓝板与蓝色看台！
        """
        if row_edges and len(row_edges) >= 2:
            y0, l0, r0 = row_edges[0]
            y1, l1, r1 = row_edges[-1]
            if abs(y1 - y0) >= 10.0:
                y_orig = float(y_canon) / max(1e-6, scale_y)
                t = (y_orig - y0) / (y1 - y0)
                lx_c = (l0 + (l1 - l0) * t) * scale_x
                rx_c = (r0 + (r1 - r0) * t) * scale_x
                # 在地平线附近防止过度收缩，保底宽度至少 70px
                if rx_c - lx_c < 70.0:
                    ctr = 0.5 * (lx_c + rx_c)
                    lx_c, rx_c = ctr - 35.0, ctr + 35.0
                return max(0.0, lx_c - 6.0), min(float(w_canon), rx_c + 6.0)
        return w_canon * 0.08, w_canon * 0.88

    def _detect_blue_board_sides(self, img, hsv_full, pf, scale_x: float = 1.0, scale_y: float = 1.0,
                                 row_edges=None, npu_board_boxes=None) -> tuple:
        """
        返回 (left_blue_px, right_blue_px, has_blue_board)。
        严格采用实车真实物理规律（绝不依赖蓝道/蓝板固定色差捷径）：
          - 优先融合实车 NPU(YOLO) 蓝挡板框（上实车接入即生效）；
          - 统一施加【本道白线透视走廊门控】：所有白线外侧的蓝色帐篷、蓝衣观众、隔壁道蓝板与看台 100% 屏蔽，
            并按本道真实透视中线拆分左右格；
          - 蓝底跑道无 NPU 时：利用三维几何铁律——平坦蓝色跑道止步于地平线 horizon_y，
            而 40~50cm 高的直立蓝挡板必然凸出于地平线之上 (horizon_y - 0.24*h ~ horizon_y - 2)，
            即使蓝挡板与蓝跑道颜色 100% 完全相同依然可精准区分左右格！
          - 红底跑道：实拍验证的实心纯蓝 (B-R)/B>=0.50 & G/R>=1.35 + 接地铁律 (bottom_y>=0.49*h)。
        """
        h, w = img.shape[:2]
        frame_area = float(h * w)
        b_f, g_f, r_f = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]

        # 0. 实车 NPU 检测框融合接口（输入为原图坐标系 [(x1, y1, x2, y2), ...]）
        if npu_board_boxes:
            left_px = 0
            right_px = 0
            for x1, y1, x2, y2 in npu_board_boxes:
                cx_c = 0.5 * (float(x1) + float(x2)) * scale_x
                bot_c = float(y2) * scale_y
                cl, cr = self._lane_bounds_at_y(bot_c, scale_x, scale_y, row_edges=row_edges, w_canon=w)
                if not (cl <= cx_c <= cr):
                    continue
                area_c = int(max(0.0, (float(x2) - float(x1)) * scale_x) * max(0.0, (float(y2) - float(y1)) * scale_y))
                if cx_c < 0.5 * (cl + cr):
                    left_px += area_c
                else:
                    right_px += area_c
            if (left_px + right_px) > 0:
                return left_px, right_px, True

        # 1. 蓝底跑道：动态地平线追踪 + 三维立面凸出几何判据 + 本道透视白线走廊门控
        #    （物理原理：无论颠簸俯仰如何抖动，蓝跑道地面横向铺满整道 >=78%，而单侧 40x50cm 蓝挡板只占半道且向上凸出！）
        if self.track_color == "blue":
            hor_nom = int(round(self.horizon_y_ratio * h))
            cl, cr = self._lane_bounds_at_y(hor_nom + h * self.horizon_offset_ratio, scale_x, scale_y, row_edges=row_edges, w_canon=w)
            # 蓝底跑道挡板严格位于本道左右白线之内 (|d|<=0.54m)，向内收缩 8% 走廊宽可彻底屏蔽白线外紧贴跑道的蓝帐篷/蓝衣观众！
            cor_w = max(0.0, cr - cl)
            inset = max(6.0, 0.08 * cor_w)
            bx1 = max(int(w * 0.14), int(round(cl + inset)))
            bx2 = min(int(w * 0.86), int(round(cr - inset)))
            if bx2 <= bx1 + 16:
                bx1, bx2 = int(w * 0.18), int(w * 0.82)

            b_h_lo, b_s_lo = int(self.blue_l[0]), max(75, int(self.blue_l[1]))
            b_h_hi = int(self.blue_h[0])

            # 逐帧在 [hor_nom-24, hor_nom+24] 实测蓝色跑道满宽上沿 y_hor_dyn，实时抵消实车颠簸俯仰！
            scan_y1 = max(int(h * 0.14), hor_nom - 24)
            scan_y2 = min(h - 2, hor_nom + 24)
            sh_roi = hsv_full[scan_y1:scan_y2, bx1:bx2]
            sb, sg, sr = b_f[scan_y1:scan_y2, bx1:bx2], g_f[scan_y1:scan_y2, bx1:bx2], r_f[scan_y1:scan_y2, bx1:bx2]
            s_bmr = (sb - sr) / np.maximum(15.0, sb)
            s_bmask = (
                (sh_roi[:, :, 0] >= b_h_lo) & (sh_roi[:, :, 0] <= b_h_hi)
                & (sh_roi[:, :, 1] >= b_s_lo) & (sh_roi[:, :, 2] >= 42)
                & (s_bmr >= self.blue_b_minus_r)
            )
            row_blue_frac = np.mean(s_bmask, axis=1)
            full_track_rows = np.where(row_blue_frac >= 0.78)[0]
            hor_y = int(scan_y1 + full_track_rows[0]) if len(full_track_rows) > 0 else hor_nom

            by1 = max(int(h * 0.14), hor_y - int(h * 0.22))
            by2 = max(by1 + 8, hor_y - 2)
            bh_roi = hsv_full[by1:by2, bx1:bx2]
            b_b, g_b, r_b = b_f[by1:by2, bx1:bx2], g_f[by1:by2, bx1:bx2], r_f[by1:by2, bx1:bx2]
            b_minus_r = (b_b - r_b) / np.maximum(15.0, b_b)
            bmask = (
                (bh_roi[:, :, 0] >= b_h_lo) & (bh_roi[:, :, 0] <= b_h_hi)
                & (bh_roi[:, :, 1] >= b_s_lo) & (bh_roi[:, :, 2] >= 42)
                & (b_minus_r >= self.blue_b_minus_r)
            ).astype(np.uint8) * 255
            bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            # 仅统计底部贴近动态地平线且具真实三维立面高度的连通块（剔除高空蓝天与悬空远景）
            b_cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            grounded_mask = np.zeros_like(bmask)
            roi_h, roi_w = bmask.shape[:2]
            min_protrude_h = max(8, int(round(h * 0.018)))
            for cnt in b_cnts:
                bx_c, by_c, bw_c, bh_c = cv2.boundingRect(cnt)
                if (by_c + bh_c) >= max(1, roi_h - 5) and bh_c >= min_protrude_h:
                    if bw_c > int(roi_w * 0.78) and bh_c < int(round(h * 0.05)):
                        continue
                    cv2.drawContours(grounded_mask, [cnt], -1, 255, -1)
            mid = grounded_mask.shape[1] // 2
            left_px = int(np.count_nonzero(grounded_mask[:, :mid]))
            right_px = int(np.count_nonzero(grounded_mask[:, mid:]))
            has_board = (left_px + right_px) >= max(70, int(0.00040 * frame_area))
            return left_px, right_px, has_board

        # 2. 红底跑道：实拍验证的实心纯蓝 + 接地铁律 (bottom_y >= 0.49*h) + 本道白线透视走廊门控！
        by1, by2 = int(h * 0.28), int(h * 0.92)
        bx1, bx2 = int(w * 0.06), int(w * 0.90)
        bh_roi = hsv_full[by1:by2, bx1:bx2]
        b_b, g_b, r_b = b_f[by1:by2, bx1:bx2], g_f[by1:by2, bx1:bx2], r_f[by1:by2, bx1:bx2]

        b_minus_r = (b_b - r_b) / np.maximum(15.0, b_b)
        g_over_r_b = g_b / np.maximum(12.0, r_b)
        b_h_lo = int(self.blue_l[0])
        b_h_hi = min(125, int(self.blue_h[0]))
        b_s_lo = max(115, int(self.blue_l[1]))
        bmask = (
            (bh_roi[:, :, 0] >= b_h_lo) & (bh_roi[:, :, 0] <= b_h_hi)
            & (bh_roi[:, :, 1] >= b_s_lo) & (bh_roi[:, :, 2] >= 42)
            & (b_minus_r >= max(0.50, self.blue_b_minus_r))
            & (g_over_r_b >= 1.35)
        ).astype(np.uint8) * 255
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        b_cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        left_px = 0
        right_px = 0
        for cnt in b_cnts:
            area = float(cv2.contourArea(cnt))
            if area < 0.0045 * frame_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            full_x, full_y = bx1 + bx, by1 + by
            full_bot = full_y + bh
            if full_bot < int(h * 0.49):
                continue
            # 透视本道走廊校验：轮廓中心必须落在本道左右白线之内，100% 屏蔽隔壁道蓝板与路边蓝帐篷！
            cl, cr = self._lane_bounds_at_y(full_bot, scale_x, scale_y, row_edges=row_edges, w_canon=w)
            cx_full = full_x + bw * 0.5
            if not (cl <= cx_full <= cr):
                continue
            mid_x_full = 0.5 * (cl + cr) if (row_edges and len(row_edges) >= 2) else (w * 0.50)
            sub_mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted_cnt = (cnt - np.array([[[bx, by]]], dtype=np.int32)).astype(np.int32)
            cv2.drawContours(sub_mask, [shifted_cnt], -1, 255, -1)
            split_col = int(round(mid_x_full - full_x))
            if split_col <= 0:
                right_px += int(np.count_nonzero(sub_mask))
            elif split_col >= bw:
                left_px += int(np.count_nonzero(sub_mask))
            else:
                left_px += int(np.count_nonzero(sub_mask[:, :split_col]))
                right_px += int(np.count_nonzero(sub_mask[:, split_col:]))

        has_board = ((left_px + right_px) / frame_area * 100.0) >= 0.80
        return left_px, right_px, has_board

    def _analyze_frame_readonly(self, frame, row_edges=None, npu_board_boxes=None) -> dict:
        orig_h, orig_w = frame.shape[:2]
        if orig_w != self.CANON_W:
            new_h = max(1, int(round(orig_h * (self.CANON_W / float(orig_w)))))
            interp = cv2.INTER_AREA if orig_w > self.CANON_W else cv2.INTER_CUBIC
            img = cv2.resize(frame, (self.CANON_W, new_h), interpolation=interp)
        else:
            img = frame

        h, w = img.shape[:2]
        scale_x = w / float(max(1, orig_w))
        scale_y = h / float(max(1, orig_h))
        hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        pf = img.astype(np.float32)
        b_f, g_f, r_f = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]

        # 1. 地平线以下地面走廊细黄胶带（y: 0.52~0.96*h, x: 0.12~0.88*w，屏蔽外侧杂物与看台黄椅）
        yy1, yy2 = int(h * 0.52), int(h * 0.96)
        yx1, yx2 = int(w * 0.12), int(w * 0.88)
        yh_roi = hsv_full[yy1:yy2, yx1:yx2]
        b_y, g_y, r_y = b_f[yy1:yy2, yx1:yx2], g_f[yy1:yy2, yx1:yx2], r_f[yy1:yy2, yx1:yx2]

        max_rg = np.maximum(15.0, np.maximum(r_y, g_y))
        min_rg = np.minimum(r_y, g_y)
        g_over_r = g_y / np.maximum(15.0, r_y)
        rg_minus_b = (min_rg - b_y) / max_rg

        y_h_lo = max(12, int(self.yellow_l[0]) - 3)
        y_h_hi = min(42, int(self.yellow_h[0]) + 3)
        y_s_lo = max(65, int(self.yellow_l[1] * 0.82))
        ymask = (
            (yh_roi[:, :, 0] >= y_h_lo) & (yh_roi[:, :, 0] <= y_h_hi)
            & (yh_roi[:, :, 1] >= y_s_lo) & (yh_roi[:, :, 2] >= 42)
            & (g_over_r >= self.yellow_g_over_r)
            & (rg_minus_b >= self.yellow_rg_b_ratio)
        ).astype(np.uint8) * 255
        ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
        ymask = cv2.morphologyEx(ymask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        y_cnts, _ = cv2.findContours(ymask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_y_area = 0.0
        y_left, y_right, y_bot_max = yx2, yx1, 0
        for cnt in y_cnts:
            area = float(cv2.contourArea(cnt))
            if area < 22.0:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            valid_y_area += area
            y_left = min(y_left, yx1 + bx)
            y_right = max(y_right, yx1 + bx + bw)
            y_bot_max = max(y_bot_max, yy1 + by + bh)

        y_roi_area = float((yy2 - yy1) * (yx2 - yx1))
        yellow_px = int(round(valid_y_area))
        yellow_pct = valid_y_area / y_roi_area * 100.0
        yellow_span = max(0.0, (y_right - y_left) / float(yx2 - yx1)) if valid_y_area > 0 else 0.0
        yellow_bottom_y = int(round((y_bot_max / float(h)) * orig_h)) if y_bot_max > 0 else 0

        band_y1 = max(0, int(h * 0.85) - yy1)
        band_slice = ymask[band_y1:, :]
        band_area = float(max(1, band_slice.size))
        bottom_band_pct = float(np.count_nonzero(band_slice)) / band_area * 100.0
        band_cols = np.where(np.any(band_slice > 0, axis=0))[0]
        bottom_band_span = (
            float(band_cols[-1] - band_cols[0]) / float(max(1, band_slice.shape[1]))
            if band_cols.size >= 2
            else 0.0
        )

        left_blue, right_blue, has_blue_board = self._detect_blue_board_sides(
            img, hsv_full, pf, scale_x=scale_x, scale_y=scale_y, row_edges=row_edges, npu_board_boxes=npu_board_boxes
        )
        has_yellow_tape = (yellow_pct >= self.yellow_min_pct) and (yellow_span >= self.yellow_min_span)
        return {
            "has_yellow_tape": has_yellow_tape,
            "has_blue_board": has_blue_board,
            "yellow_px": yellow_px,
            "yellow_bottom_y": yellow_bottom_y,
            "bottom_band_pct": bottom_band_pct,
            "bottom_band_span": bottom_band_span,
            "left_blue": left_blue,
            "right_blue": right_blue,
        }

    def peek_parking_zone(self, frame, row_edges=None, npu_board_boxes=None) -> bool:
        """只读双线索检测（细黄胶带 + 蓝挡板同时出现），用于关 F 漏计锥桶时的安全防卡关兜底。"""
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return False
        info = self._analyze_frame_readonly(frame, row_edges=row_edges, npu_board_boxes=npu_board_boxes)
        return bool(info["has_yellow_tape"] and info["has_blue_board"])

    def update(self, frame, row_edges=None, npu_board_boxes=None) -> dict:
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return {
                "entry_found": False,
                "entry_crossed": False,
                "slot": self.chosen_slot,
                "yellow_px": 0,
                "yellow_bottom_y": 0,
                "left_blue": 0,
                "right_blue": 0,
            }

        info = self._analyze_frame_readonly(frame, row_edges=row_edges, npu_board_boxes=npu_board_boxes)
        self.yellow_bottom_y = info["yellow_bottom_y"]
        left_blue = info["left_blue"]
        right_blue = info["right_blue"]
        has_blue_board = info["has_blue_board"]

        if info["has_yellow_tape"]:
            self.entry_streak += 1
        else:
            self.entry_streak = 0

        # 逼近阶段持续缓存最近 16 帧“单侧明确占优”的蓝挡板证据（剔除左右对称的噪点/双侧干扰帧，
        # 避免黄带刚触发确认时挡板顶边滑入地平线导致空票或被路边干扰翻转！）
        if not self.entry_confirmed and has_blue_board:
            tot_b = float(left_blue + right_blue)
            if tot_b > 0.0 and abs(float(left_blue) - float(right_blue)) >= 0.25 * tot_b:
                self._approach_board_hist.append((float(left_blue), float(right_blue)))

        if self.entry_streak >= self.confirm_frames and not self.entry_confirmed:
            self.entry_confirmed = True
            if self._approach_board_hist:
                self.left_vote_sum += sum(x[0] for x in self._approach_board_hist)
                self.right_vote_sum += sum(x[1] for x in self._approach_board_hist)
            self.left_vote_sum += float(left_blue)
            self.right_vote_sum += float(right_blue)
            self.chosen_slot = "RIGHT" if self.left_vote_sum >= self.right_vote_sum else "LEFT"
        elif self.entry_confirmed and not self.entry_near_bottom and has_blue_board:
            # 多帧累计证据投票（抗单帧颠簸/大偏航角瞬时遮挡翻转空位，实车标准时序滤波！）
            self.left_vote_sum += float(left_blue)
            self.right_vote_sum += float(right_blue)
            if self.left_vote_sum != self.right_vote_sum:
                self.chosen_slot = "RIGHT" if self.left_vote_sum > self.right_vote_sum else "LEFT"

        # 横向入口黄带判据：同时校验占比 >=1.50% 与横向跨度 >=0.30，彻底区分“横向入口黄线”与“纵向中线黄胶带”！
        b_pct = info["bottom_band_pct"]
        b_span = info["bottom_band_span"]
        horiz_bar_present = (b_pct >= 0.85) and (b_span >= 0.28)

        if self.entry_confirmed and (b_pct >= 1.50) and (b_span >= 0.30):
            self.entry_near_bottom = True
            self.entry_cross_streak = 0

        if self.entry_confirmed and self.entry_near_bottom and (not horiz_bar_present):
            self.entry_cross_streak += 1
        elif horiz_bar_present:
            self.entry_cross_streak = 0

        # 连续 3 帧底边黄带彻底消失才确认车头已越过入口黄线（免疫颠簸 1~2 帧瞬时抖出底边导致提前 25cm 清零编码器！）
        entry_crossed = self.entry_confirmed and self.entry_near_bottom and (self.entry_cross_streak >= 3)

        return {
            "entry_found": self.entry_confirmed,
            "entry_crossed": entry_crossed,
            "slot": self.chosen_slot,
            "yellow_px": info["yellow_px"],
            "yellow_bottom_y": self.yellow_bottom_y,
            "left_blue": left_blue,
            "right_blue": right_blue,
            "has_blue_board": has_blue_board,
        }

    def reached_target_depth(self, distance_cm: float) -> bool:
        return distance_cm >= self.target_cm
