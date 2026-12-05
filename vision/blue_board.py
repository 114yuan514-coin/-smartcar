#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 B：蓝色挡板三态发车锁（WAIT_BOARD -> BOARD_READY -> GO 永久退役）
红线 5：连续 >=3 帧防抖；支持空跑道底噪 bg_ratio 动态抬升移开门槛，兼容红/蓝底跑道。
"""

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class BlueBoardLauncher:
    def __init__(self, cfg: dict):
        v = cfg["vision"]
        self.roi_box = tuple(v["board_roi"])  # (y1, y2, x1, x2)
        self.on_thresh = float(v["board_on_ratio"])
        self.bg_ratio = float(v.get("board_bg_ratio", 0.0))
        self.off_thresh = max(float(v["board_off_ratio"]), round(self.bg_ratio + 0.08, 3))
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))
        self.blue_lower = np.array(v["blue_hsv_lower"]) if np is not None else v["blue_hsv_lower"]
        self.blue_upper = np.array(v["blue_hsv_upper"]) if np is not None else v["blue_hsv_upper"]
        self.reset()

    def reset(self):
        self.state = "WAIT_BOARD"
        self.launch_done = False
        self.on_cnt = 0
        self.off_cnt = 0

    def calibrate_background(self, empty_frame) -> float:
        """发车前对着空跑道采样 1 帧更新 bg_ratio，防止蓝底跑道串色卡死。"""
        ratio = self.calc_blue_ratio(empty_frame)
        self.bg_ratio = ratio
        self.off_thresh = max(self.off_thresh, round(ratio + 0.08, 3))
        return self.off_thresh

    def calc_blue_ratio(self, frame) -> float:
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return 0.0
        y1, y2, x1, x2 = self.roi_box
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return float(np.count_nonzero(mask)) / float(roi.shape[0] * roi.shape[1])

    def update(self, frame):
        if self.launch_done:
            return self.state, 0.0
        if frame is None or getattr(frame, "size", 0) == 0:
            return self.state, 0.0

        ratio = self.calc_blue_ratio(frame)
        if self.state == "WAIT_BOARD":
            if ratio >= self.on_thresh:
                self.on_cnt += 1
            else:
                self.on_cnt = 0
            if self.on_cnt >= self.confirm_frames:
                self.state = "BOARD_READY"
                self.off_cnt = 0
        elif self.state == "BOARD_READY":
            if ratio <= self.off_thresh:
                self.off_cnt += 1
            else:
                self.off_cnt = 0
            if self.off_cnt >= self.confirm_frames:
                self.state = "GO"
                self.launch_done = True
        return self.state, ratio
