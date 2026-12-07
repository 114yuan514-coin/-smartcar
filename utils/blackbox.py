#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量黑匣子（红线 8 合规实现）：
  - 只在状态切换、看门狗告警、视觉降级瞬间写文本日志 + 抓拍低体积 JPEG 关键帧 (~15-30KB)；
  - 严禁在主循环每帧存图或录大视频，彻底保护 32GB 存储与实时帧率。
"""

import os
import queue
import threading
import time

try:
    import cv2
except ImportError:
    cv2 = None


class LiteBlackbox:
    """
    轻量异步黑匣子（红线 8 合规实现）：
      - 主循环调用 log_event() 仅做 O(1) 内存入队（<0.1ms），绝不阻塞 50Hz 控制回路；
      - 后台守护线程异步写文本日志与关键帧 JPEG；队列满时安全丢弃非致命条目防内存膨胀。
    """

    def __init__(self, log_dir: str = "blackbox_logs", jpeg_quality: int = 65, async_io: bool = True):
        self.log_dir = log_dir
        self.jpeg_quality = int(jpeg_quality)
        self.async_io = bool(async_io)
        os.makedirs(self.log_dir, exist_ok=True)
        run_tag = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = os.path.join(self.log_dir, f"blackbox_{run_tag}.log")
        self._snap_seq = 0
        self.dropped_logs = 0
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write(f"=== smartcar_2026 LiteBlackbox 启动 ({run_tag}) ===\n")

        self._queue = queue.Queue(maxsize=64)
        self._stop_ev = threading.Event()
        self._worker = None
        if self.async_io:
            self._worker = threading.Thread(target=self._writer_loop, daemon=True)
            self._worker.start()

    def _write_item(self, line: str, stage: str, event: str, frame, snap_path: str):
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

        if frame is not None and snap_path and cv2 is not None and getattr(frame, "size", 0) > 0:
            try:
                cv2.putText(
                    frame,
                    f"{stage} | {event}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                )
                ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    with open(snap_path, "wb") as img_f:
                        img_f.write(encoded.tobytes())
            except OSError:
                pass

    def _writer_loop(self):
        while not self._stop_ev.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            try:
                self._write_item(*item)
            finally:
                self._queue.task_done()

    def log_event(self, stage: str, event: str, detail: str, frame=None, tag: str = None):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] [{stage:<16}] [{event:<12}] {detail}"

        snap_path = None
        frame_copy = None
        if frame is not None and tag and cv2 is not None and getattr(frame, "size", 0) > 0:
            self._snap_seq += 1
            snap_path = os.path.join(self.log_dir, f"snap_{self._snap_seq:03d}_{tag}.jpg")
            frame_copy = frame.copy()

        if self.async_io and self._worker is not None and self._worker.is_alive():
            try:
                self._queue.put_nowait((line, stage, event, frame_copy, snap_path))
            except queue.Full:
                self.dropped_logs += 1
        else:
            self._write_item(line, stage, event, frame_copy, snap_path)
        return line, snap_path

    def flush(self, timeout: float = 1.0):
        """等待后台异步日志落盘完成（程序退出时调用）。"""
        if not self.async_io or self._worker is None:
            return
        deadline = time.monotonic() + max(0.05, float(timeout))
        while not self._queue.empty() and time.monotonic() < deadline:
            self._stop_ev.wait(0.02)

    def close(self):
        self.flush(timeout=1.0)
        self._stop_ev.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=0.5)
