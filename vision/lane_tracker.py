#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 C：跑道白线中心向外扫描（防隔壁道干扰） + 单边半宽补线 + TRACK_DIR 镜像 + PD 转向
"""

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class LaneTrackerPD:
    def __init__(self, cfg: dict):
        v = cfg["vision"]
        c = cfg["control"]
        cam = cfg["camera"]
        self.img_w = int(cam["width"])
        self.img_center = self.img_w // 2
        self.horizon_y = float(cam.get("horizon_y", 215.0))
        self.track_dir = int(cfg["track_dir"])  # +1 顺时针 / -1 逆时针
        self.scan_rows = [int(r) for r in v["lane_scan_rows"]]
        self.white_lower = np.array([0, 0, int(v["white_v_min"])]) if np is not None else [0, 0, int(v["white_v_min"])]
        self.white_upper = np.array([179, int(v["white_s_max"]), 255]) if np is not None else [179, int(v["white_s_max"]), 255]
        self.kp = float(c["kp"])
        self.kd = float(c["kd"])
        self.steer_limit = abs(float(c["servo_limit_deg"]))
        self.default_half_width = float(v["default_half_width"])
        self.reset()

    def reset(self):
        self.half_width = self.default_half_width
        # 按透视行分别维护半道宽（读取 JSON camera.horizon_y 标定值，杜绝单行丢边补线 ±45px 跳变！）
        ref_y = float(self.scan_rows[len(self.scan_rows) // 2]) if self.scan_rows else 350.0
        y_hor = self.horizon_y
        self.row_half_widths = [
            self.default_half_width * max(0.55, min(1.65, (float(y) - y_hor) / max(30.0, ref_y - y_hor)))
            for y in self.scan_rows
        ]
        self.last_error = 0.0
        self.last_center = float(self.img_center)
        self.last_left_x = None
        self.last_right_x = None
        self.last_row_edges = []  # [(y, lx, rx), ...] 用于按真实透视斜率精确外推任意高度的本道走廊边界

    def _scan_row_from_center(self, mask, row_y: int):
        h, w = mask.shape[:2]
        if row_y < 0 or row_y >= h:
            return None, None
        row = mask[row_y, :]
        start = max(1, min(w - 2, self.img_center))

        lx = None
        for x in range(start, -1, -1):
            if row[x] > 0:
                lx = x
                break
        rx = None
        for x in range(start, w):
            if row[x] > 0:
                rx = x
                break
        return lx, rx

    def process_frame(self, frame) -> dict:
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return {
                "valid": False,
                "mode": "EMPTY_FRAME",
                "center": self.last_center,
                "error": self.last_error,
                "steer": 0.0,
                "warn_edge": True,
                "left_x": self.last_left_x,
                "right_x": self.last_right_x,
            }

        # 曝光不变相对白度分割（min(R,G,B) + 低饱和度 rel_sat<=0.38）：树荫/云层/强光均自适应免调死阈值！
        h_f, w_f = frame.shape[:2]
        band_y1 = max(0, min(self.scan_rows) - 12)
        band_y2 = min(h_f, max(self.scan_rows) + 12)
        band = frame[band_y1:band_y2, :].astype(np.float32)
        min_rgb = np.min(band, axis=2)
        max_rgb = np.max(band, axis=2)
        rel_sat = (max_rgb - min_rgb) / np.maximum(15.0, max_rgb)

        p50_w = float(np.percentile(min_rgb, 50))
        p99_w = float(np.percentile(min_rgb, 99))
        contrast_w = p99_w - p50_w

        mask = np.zeros((h_f, w_f), dtype=np.uint8)
        if contrast_w >= 26.0:
            thr_w = max(45.0, p50_w + 0.42 * contrast_w)
            sub_mask = ((min_rgb >= thr_w) & (rel_sat <= 0.38)).astype(np.uint8) * 255
            sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mask[band_y1:band_y2, :] = sub_mask

        centers, modes, row_edges = [], [], []
        last_lx, last_rx = None, None
        has_valid_lane = False
        for idx, y in enumerate(self.scan_rows):
            lx, rx = self._scan_row_from_center(mask, y)
            row_hw = self.row_half_widths[idx]
            if lx is not None and rx is not None and (rx - lx) > 100:
                c = (lx + rx) / 2.0
                self.row_half_widths[idx] = 0.72 * row_hw + 0.28 * ((rx - lx) / 2.0)
                modes.append("BOTH")
                has_valid_lane = True
                row_edges.append((float(y), float(lx), float(rx)))
            elif lx is not None and rx is not None:
                # 中间出现窄间距白块（典型：斑马线白条纹）-> 保持直行中线，绝不瞎偏航！
                c = float(self.img_center)
                modes.append("ZEBRA_HOLD")
            elif lx is not None and rx is None:
                c = lx + row_hw
                modes.append("COMPLEMENT_RIGHT")
                has_valid_lane = True
                row_edges.append((float(y), float(lx), float(lx + 2.0 * row_hw)))
            elif lx is None and rx is not None:
                c = rx - row_hw
                modes.append("COMPLEMENT_LEFT")
                has_valid_lane = True
                row_edges.append((float(y), float(rx - 2.0 * row_hw), float(rx)))
            else:
                # 真正双线全丢：基于上帧有效中线做单次微调（严禁累积发散写回 last_center！）
                c = max(80.0, min(float(self.img_w - 80), self.last_center + 8.0 * self.track_dir))
                modes.append("LOST_BOTH")
            centers.append(c)
            if lx is not None and (rx is None or (rx - lx) > 100):
                last_lx = lx
            if rx is not None and (lx is None or (rx - lx) > 100):
                last_rx = rx

        if self.row_half_widths:
            self.half_width = float(self.row_half_widths[len(self.row_half_widths) // 2])

        lane_center = float(np.mean(centers)) if centers else self.last_center
        error = lane_center - self.img_center
        # 微分项防单帧毛刺限幅（防止单行偶发缺线把 kd 放大成瞬间甩头）
        d_err = max(-18.0, min(18.0, error - self.last_error))
        raw_steer = self.kp * error + self.kd * d_err
        steer = max(-self.steer_limit, min(self.steer_limit, float(raw_steer)))

        warn_edge = abs(error) > self.half_width * 0.55 or (modes and modes[0] == "LOST_BOTH")
        self.last_error = error
        if has_valid_lane:
            self.last_center = lane_center
            self.last_row_edges = row_edges
        self.last_left_x = last_lx
        self.last_right_x = last_rx

        return {
            "valid": True,
            "mode": modes[0] if modes else "LOST_BOTH",
            "center": lane_center,
            "error": error,
            "steer": steer,
            "warn_edge": warn_edge,
            "left_x": last_lx,
            "right_x": last_rx,
            "row_edges": self.last_row_edges,
        }
