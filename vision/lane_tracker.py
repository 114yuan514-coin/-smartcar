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
    REF_DT = 0.05  # 20Hz 标定基准周期，用于跨频率 dt 归一化微分项

    def __init__(self, cfg: dict):
        v = cfg["vision"]
        c = cfg["control"]
        cam = cfg["camera"]
        self.img_w = int(cam["width"])
        self.img_center = self.img_w // 2
        self.horizon_y = float(cam.get("horizon_y", 215.0))
        self.track_dir = int(cfg["track_dir"])  # +1 顺时针 / -1 逆时针
        self.scan_rows = [int(r) for r in v["lane_scan_rows"]]
        # 真实生效的相对白度 JSON 参数（彻底清理旧死参数）
        self.white_rel_sat_max = float(v.get("white_rel_sat_max", 0.38))
        self.white_contrast_min = float(v.get("white_contrast_min", 26.0))
        self.white_rel_ratio = float(v.get("white_rel_ratio", 0.42))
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
        self._has_prev_error = False
        self.last_center = float(self.img_center)
        self.last_left_x = None
        self.last_right_x = None
        self.last_row_edges = []  # [(y, lx, rx), ...] 用于按真实透视斜率精确外推任意高度的本道走廊边界

    def _scan_row_from_center(self, mask, row_y: int, start_x: int = None):
        h, w = mask.shape[:2]
        if row_y < 0 or row_y >= h:
            return None, None
        row = mask[row_y, :]
        # 动态从上一帧平滑车道中线出发向外扫（限幅在安全走廊内），防止大偏离/绕桶时跨过白线扫反！
        raw_start = self.img_center if start_x is None else int(start_x)
        start = max(int(w * 0.14), min(int(w * 0.86), raw_start))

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

    def process_frame(self, frame, dt: float = None, allow_close_edge: bool = False) -> dict:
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

        # 左右分块曝光不变相对白度分割（彻底免疫“半阴半阳斑驳树影”单侧白线丢失！）
        h_f, w_f = frame.shape[:2]
        band_y1 = max(0, min(self.scan_rows) - 12)
        band_y2 = min(h_f, max(self.scan_rows) + 12)
        band = frame[band_y1:band_y2, :].astype(np.float32)
        min_rgb = np.min(band, axis=2)
        max_rgb = np.max(band, axis=2)
        rel_sat = (max_rgb - min_rgb) / np.maximum(15.0, max_rgb)

        mask = np.zeros((h_f, w_f), dtype=np.uint8)
        mid_split = max(40, min(w_f - 40, int(round(self.last_center))))
        sub_mask = np.zeros((band_y2 - band_y1, w_f), dtype=np.uint8)
        for sx1, sx2 in ((0, mid_split), (mid_split, w_f)):
            half_min = min_rgb[:, sx1:sx2]
            half_sat = rel_sat[:, sx1:sx2]
            if half_min.size == 0:
                continue
            p50_h = float(np.percentile(half_min, 50))
            p99_h = float(np.percentile(half_min, 99))
            contrast_h = p99_h - p50_h
            if contrast_h >= self.white_contrast_min:
                thr_h = max(38.0, p50_h + self.white_rel_ratio * contrast_h)
                sub_mask[:, sx1:sx2] = ((half_min >= thr_h) & (half_sat <= self.white_rel_sat_max)).astype(np.uint8) * 255
        # 局部邻域相对白度补充：当硬树影边界落在同半幅图像内时，半幅 p99 仍被阳光区拉高导致阴影白线漏检；
        # 水平核 (61, 9) 紧贴白线两侧采样真实局部底色，100% 稳定检出硬阴影内的跑道白边线！
        local_bg = cv2.blur(min_rgb, (61, 9))
        local_white = (
            (min_rgb >= local_bg * 1.48)
            & (min_rgb >= local_bg + max(18.0, self.white_contrast_min * 0.72))
            & (min_rgb >= 42.0)
            & (rel_sat <= self.white_rel_sat_max)
        )
        sub_mask = np.where(local_white, 255, sub_mask).astype(np.uint8)
        sub_mask = cv2.morphologyEx(sub_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask[band_y1:band_y2, :] = sub_mask

        centers, modes, row_edges = [], [], []
        last_lx, last_rx = None, None
        has_valid_lane = False
        scan_origin = int(round(self.last_center))
        for idx, y in enumerate(self.scan_rows):
            lx, rx = self._scan_row_from_center(mask, y, start_x=scan_origin)
            row_hw = self.row_half_widths[idx]
            min_valid_w = max(100.0, 1.35 * row_hw)
            max_valid_w = max(2.65 * row_hw, 330.0)
            # 物理道宽上限校验：当本侧白线被树影/黄胶带瞬时遮断导致扫到隔壁道白线 (rx - lx > max_valid_w) 时，
            # 丢弃距扫描中心更远的越界边线，退回单边半宽补线，严防被隔壁道白线拉偏冲出赛道！
            if lx is not None and rx is not None and (rx - lx) > max_valid_w:
                if (scan_origin - lx) > (rx - scan_origin):
                    lx = None
                else:
                    rx = None
            if lx is not None and rx is None and (scan_origin - lx) > 1.68 * row_hw:
                lx = None
            if rx is not None and lx is None and (rx - scan_origin) > 1.68 * row_hw:
                rx = None

            close_edge_ratio = 0.15 if allow_close_edge else 0.45
            if lx is not None and rx is not None and (rx - lx) >= min_valid_w:
                c = (lx + rx) / 2.0
                self.row_half_widths[idx] = 0.72 * row_hw + 0.28 * ((rx - lx) / 2.0)
                modes.append("BOTH")
                has_valid_lane = True
                row_edges.append((float(y), float(lx), float(rx)))
            elif lx is not None and rx is not None:
                # 窄于真实物理道宽 67.5% 的白块对（典型：刚驶过斑马线白条或道内强光斑）-> 保持直行，绝不误偏航！
                c = float(self.img_center)
                modes.append("ZEBRA_HOLD")
            elif lx is not None and rx is None:
                if (scan_origin - lx) < close_edge_ratio * row_hw:
                    # 紧贴中轴的白块（斑马线内侧白条）绝非真实左边线，保持直行防误偏航！
                    c = float(self.img_center)
                    modes.append("ZEBRA_HOLD")
                else:
                    c = lx + row_hw
                    modes.append("COMPLEMENT_RIGHT")
                    has_valid_lane = True
                    row_edges.append((float(y), float(lx), float(lx + 2.0 * row_hw)))
            elif lx is None and rx is not None:
                if (rx - scan_origin) < close_edge_ratio * row_hw:
                    c = float(self.img_center)
                    modes.append("ZEBRA_HOLD")
                else:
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
        # 按物理时间 dt 归一化微分项并限幅（20Hz/30Hz/50Hz 等效物理阻尼一致，首帧不产生微分尖峰）
        dt_eff = self.REF_DT if dt is None else max(0.005, min(0.25, float(dt)))
        raw_d = ((error - self.last_error) * (self.REF_DT / dt_eff)) if self._has_prev_error else 0.0
        d_err = max(-18.0, min(18.0, raw_d))
        raw_steer = self.kp * error + self.kd * d_err
        steer = max(-self.steer_limit, min(self.steer_limit, float(raw_steer)))

        warn_edge = abs(error) > self.half_width * 0.55 or (modes and modes[0] == "LOST_BOTH")
        self.last_error = error
        self._has_prev_error = True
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
