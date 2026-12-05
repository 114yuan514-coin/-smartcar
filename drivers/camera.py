#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双摄硬件抽象层（前摄 /dev/cam_front + 云台副摄 /dev/cam_gimbal）
严格遵循 8 条红线：
  - 严禁写死默认视频编号，设备路径必须来自 JSON 的 udev 别名配置；
  - 强制关闭自动曝光，下发手动曝光值；
  - 后台读帧线程丢旧帧只留最新帧，杜绝帧堆积；
  - 所有读图入口内建空图 None / size==0 防崩保护。
"""

import subprocess
import threading

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None


class _LatestFrameCamera:
    """单个摄像头封装：始终提供最新帧，支持 sim 与 real 双模式。"""

    def __init__(self, dev_path: str, width: int, height: int, fps: int,
                 auto_exposure: bool, manual_exposure: int, sim_mode: bool = True):
        self.dev_path = dev_path
        self.width = width
        self.height = height
        self.fps = fps
        self.auto_exposure = auto_exposure
        self.manual_exposure = manual_exposure
        self.sim_mode = sim_mode

        self._cap = None
        self._lock = threading.Lock()
        self._latest_frame = None
        self._stop_ev = threading.Event()
        self._thread = None

    def open(self) -> bool:
        if self.sim_mode:
            return True
        if cv2 is None:
            raise RuntimeError("real 模式需要安装 opencv-python (cv2)")
        if self.dev_path.startswith("/dev/video"):
            raise ValueError(f"红线拦截：严禁使用 {self.dev_path}，必须绑定 udev 别名 /dev/cam_*!")

        self._cap = cv2.VideoCapture(self.dev_path, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.apply_manual_exposure(self.manual_exposure)

        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def apply_manual_exposure(self, exposure_val: int):
        """[实车接口 - 阶段2核实] V4L2 强制关自动曝光 + 设置手动曝光。"""
        self.manual_exposure = exposure_val
        if self.sim_mode or self._cap is None or cv2 is None:
            return
        # V4L2 规范：1=手动曝光，3=自动曝光
        self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        self._cap.set(cv2.CAP_PROP_EXPOSURE, exposure_val)
        # 兜底尝试 v4l2-ctl（部分 USB 模组仅认 v4l2-ctl，非阻塞执行）
        try:
            subprocess.Popen(
                ["v4l2-ctl", "-d", self.dev_path, "-c", "auto_exposure=1",
                 "-c", f"exposure_time_absolute={max(1, abs(int(exposure_val)) * 10)}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass

    def _reader_loop(self):
        while not self._stop_ev.is_set() and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                self._stop_ev.wait(0.01)
                continue
            with self._lock:
                self._latest_frame = frame

    def read(self):
        """读取最新帧；空图返回 None（由调用方执行空图保护）。"""
        if self.sim_mode:
            return self._make_sim_road_frame()
        with self._lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _make_sim_road_frame(self):
        if np is None:
            return None
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[0 : self.height // 2, :] = (205, 195, 185)
        frame[self.height // 2 :, :] = (55, 65, 165)
        if cv2 is not None:
            cv2.line(frame, (160, self.height // 2), (160, self.height - 1), (245, 245, 245), 10)
            cv2.line(frame, (480, self.height // 2), (480, self.height - 1), (245, 245, 245), 10)
        return frame

    def close(self):
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class DualCameraManager:
    """统一管理前视摄像头与云台副摄像头。"""

    def __init__(self, cfg: dict, sim_mode: bool = True):
        dev = cfg["devices"]
        cam = cfg["camera"]
        self.front = _LatestFrameCamera(
            dev_path=dev["cam_front"],
            width=cam["width"],
            height=cam["height"],
            fps=cam["fps"],
            auto_exposure=cam["auto_exposure"],
            manual_exposure=cam["manual_exposure"],
            sim_mode=sim_mode,
        )
        self.gimbal = _LatestFrameCamera(
            dev_path=dev["cam_gimbal"],
            width=cam["width"],
            height=cam["height"],
            fps=cam["fps"],
            auto_exposure=cam["auto_exposure"],
            manual_exposure=cam["manual_exposure"],
            sim_mode=sim_mode,
        )

    def open_all(self) -> bool:
        return self.front.open() and self.gimbal.open()

    def set_qr_low_exposure(self, qr_exposure: int):
        self.gimbal.apply_manual_exposure(qr_exposure)

    def close_all(self):
        self.front.close()
        self.gimbal.close()
