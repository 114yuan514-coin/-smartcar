#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 B：蓝色挡板三态发车锁（WAIT_BOARD -> BOARD_READY -> GO 永久退役）
红线 5：连续 >=3 帧防抖；支持 STAGE_0_REMOTE 进 2 号区直道前 15 帧安全滑动中位数背景标定，
既贴合 2 号区真实光照，又物理剔除已插蓝挡板帧防污染基线！
"""

from collections import deque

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
        self.base_off_thresh = float(v["board_off_ratio"])
        self.bg_ratio = float(v.get("board_bg_ratio", 0.0))
        self.off_thresh = max(self.base_off_thresh, round(self.bg_ratio + 0.08, 3))
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))
        self.blue_lower = np.array(v["blue_hsv_lower"]) if np is not None else v["blue_hsv_lower"]
        self.blue_upper = np.array(v["blue_hsv_upper"]) if np is not None else v["blue_hsv_upper"]
        self.reset()

    def reset(self):
        self.state = "WAIT_BOARD"
        self.launch_done = False
        self.on_cnt = 0
        self.off_cnt = 0
        self._bg_samples = deque(maxlen=15)
        self._last_bg_sample_t = None
        self.off_thresh = max(self.base_off_thresh, round(self.bg_ratio + 0.08, 3))

    def record_background_sample(self, frame, now_t: float = None, min_interval_sec: float = 0.15) -> float:
        """
        在 STAGE_0_REMOTE 驶向 2 号切换区途中持续采样空跑道蓝占比：
          - 仅收录 ratio < on_thresh * 0.60 的未插板帧，杜绝裁判提前插板污染背景基线；
          - 传入 now_t 时按 min_interval_sec (默认 0.15s) 节流，使 15 帧中位数窗口覆盖 ~2.25 秒空跑道历史，
            避免 50Hz 主循环 0.3s 内塞满队列被裁判衣角或刚停稳瞬间的边缘阴影顶掉有效样本！
        """
        if now_t is not None and self._last_bg_sample_t is not None:
            if (float(now_t) - self._last_bg_sample_t) < max(0.0, float(min_interval_sec)):
                return self.bg_ratio
        ratio = self.calc_blue_ratio(frame)
        if ratio < self.on_thresh * 0.60:
            self._bg_samples.append(ratio)
            if now_t is not None:
                self._last_bg_sample_t = float(now_t)
        return ratio

    def finalize_background_calibration(self) -> float:
        """
        切入 STAGE_1_LAUNCH 瞬间，取 2 号区进框前最近 <=15 帧有效空跑道样本的中位数锁定背景基线，
        并施加物理上限保护 (<= min(0.22, on_thresh - 0.12))，防止蓝底跑道串色或极端过采样。
        """
        if not self._bg_samples:
            return self.off_thresh
        ordered = sorted(self._bg_samples)
        med = ordered[len(ordered) // 2]
        cap = max(0.05, min(0.22, self.on_thresh - 0.12))
        self.bg_ratio = round(min(med, cap), 4)
        self.off_thresh = max(self.base_off_thresh, round(self.bg_ratio + 0.08, 3))
        return self.off_thresh

    def calibrate_background(self, empty_frame) -> float:
        """兼容单帧即时标定接口：采样 1 帧空跑道并立即更新中位数背景基线。"""
        self.record_background_sample(empty_frame)
        return self.finalize_background_calibration()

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
