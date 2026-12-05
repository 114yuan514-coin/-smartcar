#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5G 低延迟自适应图传编码与三档切换器（端口 19002）
  - remote_std      : 480x360 @ 20FPS（常规 5G 遥控低延迟档，约 2.5~3.2 Mbps）
  - remote_survival : 320x240 @ 12FPS（弱网/基站拥堵 <1Mbps 保命档）
  - qr_hd           : 1920x1080 @ 4FPS（4 号停车区 FINISH 高清扫码档）
核心原则：丢旧帧只发最新帧，绝不积压延迟！
"""

import time

try:
    import cv2
except ImportError:
    cv2 = None


class AdaptiveVideoStreamer:
    def __init__(self, cfg: dict):
        self.profiles = cfg["network"]["video_profiles"]
        self.active_profile_name = "remote_std"
        self._last_send_t = 0.0
        self.sent_frames = 0
        self.total_bytes = 0

    @property
    def active_profile(self) -> dict:
        return self.profiles[self.active_profile_name]

    def set_profile(self, profile_name: str):
        if profile_name not in self.profiles:
            raise ValueError(f"未知图传档位: {profile_name}")
        self.active_profile_name = profile_name

    def should_send_now(self, now_t: float = None) -> bool:
        now = time.monotonic() if now_t is None else float(now_t)
        fps = max(1, int(self.active_profile["fps"]))
        interval = 1.0 / fps
        if now - self._last_send_t >= interval:
            self._last_send_t = now
            return True
        return False

    def encode_latest_frame(self, frame):
        """将最新一帧按当前档位缩放并 JPEG 压缩；空图安全返回 None。"""
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None:
            return None
        prof = self.active_profile
        resized = cv2.resize(frame, (int(prof["width"]), int(prof["height"])))
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(prof["jpeg_quality"])])
        if not ok:
            return None
        payload = buf.tobytes()
        self.sent_frames += 1
        self.total_bytes += len(payload)
        return payload

    def estimate_mbps(self, sample_kb: float) -> float:
        fps = float(self.active_profile["fps"])
        return sample_kb * fps * 8.0 / 1000.0
