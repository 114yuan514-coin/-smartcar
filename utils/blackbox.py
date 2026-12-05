#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量黑匣子（红线 8 合规实现）：
  - 只在状态切换、看门狗告警、视觉降级瞬间写文本日志 + 抓拍低体积 JPEG 关键帧 (~15-30KB)；
  - 严禁在主循环每帧存图或录大视频，彻底保护 32GB 存储与实时帧率。
"""

import os
import time

try:
    import cv2
except ImportError:
    cv2 = None


class LiteBlackbox:
    def __init__(self, log_dir: str = "blackbox_logs", jpeg_quality: int = 65):
        self.log_dir = log_dir
        self.jpeg_quality = int(jpeg_quality)
        os.makedirs(self.log_dir, exist_ok=True)
        run_tag = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(self.log_dir, f"blackbox_{run_tag}.log")
        self._snap_seq = 0
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(f"=== smartcar_2026 LiteBlackbox 启动 ({run_tag}) ===\n")

    def log_event(self, stage: str, event: str, detail: str, frame=None, tag: str = None):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] [{stage:<16}] [{event:<12}] {detail}"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        snap_path = None
        if frame is not None and tag and cv2 is not None and getattr(frame, "size", 0) > 0:
            self._snap_seq += 1
            vis = frame.copy()
            cv2.putText(
                vis,
                f"{stage} | {event}",
                (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
            )
            ok, encoded = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                snap_path = os.path.join(self.log_dir, f"snap_{self._snap_seq:03d}_{tag}.jpg")
                with open(snap_path, "wb") as img_f:
                    img_f.write(encoded.tobytes())
        return line, snap_path
