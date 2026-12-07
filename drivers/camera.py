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

import re
import subprocess
import threading
import time

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None


class _LatestFrameCamera:
    """单个摄像头封装：始终提供最新帧 + 帧序号去重 + USB 掉线陈旧帧超时保护，支持 sim 与 real 双模式。"""

    def __init__(self, dev_path: str, width: int, height: int, fps: int,
                 auto_exposure: bool, manual_exposure: int, sim_mode: bool = True,
                 stale_timeout_sec: float = 0.35, exposure_unit: str = "legacy_ev"):
        self.dev_path = dev_path
        self.width = width
        self.height = height
        self.fps = fps
        self.auto_exposure = auto_exposure
        self.manual_exposure = manual_exposure
        self.exposure_unit = str(exposure_unit or "legacy_ev").lower()
        self.sim_mode = sim_mode
        self.stale_timeout_sec = max(0.10, float(stale_timeout_sec))

        self._cap = None
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._latest_frame = None
        self._latest_ts = None
        self._frame_seq = 0
        self._read_failures = 0
        self._v4l2_ctrls = None
        self._exp_async_busy = False
        self.last_exposure_info = {}
        self._stop_ev = threading.Event()
        self._thread = None

    def _open_capture_unlocked(self, width: int, height: int, fps: int) -> bool:
        """底层唯一采集句柄创建入口：打开设备并下发分辨率/帧率/单帧缓冲（需在 _cap_lock 内调用）。"""
        self._cap = cv2.VideoCapture(self.dev_path, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            self._cap = None
            return False
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self._cap.set(cv2.CAP_PROP_FPS, int(fps))
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return True

    def open(self) -> bool:
        if self.sim_mode:
            return True
        if cv2 is None:
            raise RuntimeError("real 模式需要安装 opencv-python (cv2)")
        if self.dev_path.startswith("/dev/video"):
            raise ValueError(f"红线拦截：严禁使用 {self.dev_path}，必须绑定 udev 别名 /dev/cam_*!")

        with self._cap_lock:
            if not self._open_capture_unlocked(self.width, self.height, self.fps):
                return False
        self.probe_v4l2_controls()
        self.apply_manual_exposure(self.manual_exposure)

        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def probe_v4l2_controls(self) -> dict:
        """
        探测当前 USB 摄像头真实支持的 V4L2 曝光控制项与合法上下界：
          - 自动兼容不同内核版本的 `auto_exposure` / `exposure_auto` 与
            `exposure_time_absolute` / `exposure_absolute` 命名差异。
        """
        if self._v4l2_ctrls is not None:
            return self._v4l2_ctrls
        ctrls = {}
        if self.sim_mode:
            self._v4l2_ctrls = ctrls
            return ctrls
        try:
            res = subprocess.run(
                ["v4l2-ctl", "-d", self.dev_path, "--list-ctrls"],
                capture_output=True,
                text=True,
                timeout=0.4,
            )
            if res.returncode == 0 and res.stdout:
                pat = re.compile(
                    r"^\s*([a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\([^)]+\)\s*:(.*)$"
                )
                for line in res.stdout.splitlines():
                    m = pat.match(line)
                    if not m:
                        continue
                    name, rest = m.group(1), m.group(2)
                    info = {}
                    for k in ("min", "max", "default", "value"):
                        km = re.search(rf"\b{k}=(-?\d+)", rest)
                        if km:
                            info[k] = int(km.group(1))
                    ctrls[name] = info
        except (OSError, subprocess.TimeoutExpired):
            pass
        self._v4l2_ctrls = ctrls
        return ctrls

    def set_resolution(self, width: int, height: int) -> tuple:
        """
        动态切换摄像头硬件采集分辨率（例如进入 STAGE_6_FINISH 时把云台副摄切到真 1920x1080）：
          - 先尝试热切换并回读实际宽高；
          - 若 Linux UVC 驱动在 STREAMON 运行态下拒绝热改分辨率，自动在锁内 release + 重开并恢复手动曝光！
        """
        w = max(160, int(width))
        h = max(120, int(height))
        with self._lock:
            self.width = w
            self.height = h
            self._latest_frame = None
        if not self.sim_mode and self._cap is not None and cv2 is not None:
            reopened = False
            with self._cap_lock:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                act_w = int(round(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
                act_h = int(round(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
                if act_w != w or act_h != h:
                    # UVC 驱动不支持热改分辨率：安全释放并按新分辨率重新打开
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                    if self._open_capture_unlocked(w, h, self.fps):
                        reopened = True
                        act_w = int(round(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or w))
                        act_h = int(round(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or h))
                    else:
                        act_w, act_h = w, h
            if reopened:
                self.apply_manual_exposure(self.manual_exposure)
            with self._lock:
                self.width = act_w
                self.height = act_h
            return act_w, act_h
        return w, h

    def _to_v4l2_abs_exposure(self, exposure_val: int, ctrls: dict, exp_key: str) -> int:
        """
        将 JSON 曝光参数转换为 Linux V4L2 合法正整数绝对曝光值并严格钳位到设备 [min, max]：
          - exposure_unit == 'v4l2_abs' 或传入正整数：直接视为 V4L2 绝对曝光值（单位通常 100us）；
          - 兼容旧负指数 EV（如 -7 / -8）：按 2^(ev)*10000 映射到近似 100us 档位（如 -7 -> 78, -8 -> 39）。
        """
        val = int(exposure_val)
        if self.exposure_unit == "v4l2_abs" or val > 0:
            abs_val = max(1, val)
        else:
            abs_val = max(1, int(round((2.0 ** float(val)) * 10000.0)))
        if exp_key in ctrls:
            cmin = ctrls[exp_key].get("min", 1)
            cmax = ctrls[exp_key].get("max", 10000)
            abs_val = max(cmin, min(cmax, abs_val))
        return abs_val

    def _read_v4l2_ctrls(self, keys: list) -> dict:
        out = {}
        try:
            res = subprocess.run(
                ["v4l2-ctl", "-d", self.dev_path, f"--get-ctrl={','.join(keys)}"],
                capture_output=True,
                text=True,
                timeout=0.3,
            )
            if res.returncode == 0 and res.stdout:
                for line in res.stdout.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        try:
                            out[k.strip()] = int(v.strip())
                        except ValueError:
                            pass
        except (OSError, subprocess.TimeoutExpired):
            pass
        return out

    def apply_manual_exposure(self, exposure_val: int) -> dict:
        """
        [实车接口 - 阶段2核实] V4L2 强制关自动曝光 + 设置手动曝光 + 同步回读核验（仅启动与 FINISH 调用，绝不在主循环调用）。
        """
        self.manual_exposure = int(exposure_val)
        if self.sim_mode or self._cap is None or cv2 is None:
            abs_est = self._to_v4l2_abs_exposure(self.manual_exposure, {}, "exposure_time_absolute")
            self.last_exposure_info = {
                "mode": "sim",
                "target_raw": self.manual_exposure,
                "target_abs": abs_est,
                "verified": True,
            }
            return self.last_exposure_info

        ctrls = self.probe_v4l2_controls()
        ae_key = "auto_exposure" if "auto_exposure" in ctrls else (
            "exposure_auto" if "exposure_auto" in ctrls else "auto_exposure"
        )
        exp_key = "exposure_time_absolute" if "exposure_time_absolute" in ctrls else (
            "exposure_absolute" if "exposure_absolute" in ctrls else "exposure_time_absolute"
        )
        abs_val = self._to_v4l2_abs_exposure(self.manual_exposure, ctrls, exp_key)

        with self._cap_lock:
            # V4L2 规范：1=手动曝光，3=自动曝光
            self._cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
            self._cap.set(cv2.CAP_PROP_EXPOSURE, abs_val)
            rb_ae = self._cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
            rb_exp = self._cap.get(cv2.CAP_PROP_EXPOSURE)

        set_ok = False
        try:
            res = subprocess.run(
                ["v4l2-ctl", "-d", self.dev_path, "-c", f"{ae_key}=1", "-c", f"{exp_key}={abs_val}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.35,
            )
            set_ok = (res.returncode == 0)
        except (OSError, subprocess.TimeoutExpired):
            set_ok = False

        v4l2_rb = self._read_v4l2_ctrls([ae_key, exp_key])
        verified = bool(
            set_ok
            and v4l2_rb.get(ae_key) == 1
            and (exp_key in v4l2_rb and abs(v4l2_rb[exp_key] - abs_val) <= max(2, int(abs_val * 0.1)))
        )

        self.last_exposure_info = {
            "mode": "real_v4l2",
            "ae_key": ae_key,
            "exp_key": exp_key,
            "target_raw": self.manual_exposure,
            "target_abs": abs_val,
            "cv_readback_ae": rb_ae,
            "cv_readback_exp": rb_exp,
            "v4l2_readback_ae": v4l2_rb.get(ae_key),
            "v4l2_readback_exp": v4l2_rb.get(exp_key),
            "verified": verified,
        }
        return self.last_exposure_info

    def step_exposure(self, delta: int = -1) -> dict:
        """在当前曝光基础上微调一档（负值压暗防二维码过曝泛白），兼容 v4l2_abs 与负指数 EV。"""
        if self.exposure_unit == "v4l2_abs" or self.manual_exposure > 0:
            scale = 0.78 if delta < 0 else 1.25
            nxt = max(1, int(round(self.manual_exposure * scale)))
        else:
            nxt = max(-12, min(-1, self.manual_exposure + int(delta)))
        return self.apply_manual_exposure(nxt)

    def step_exposure_async(self, delta: int = -1) -> bool:
        """非阻塞异步降曝光（供 STAGE_6_FINISH 调用，避免 v4l2-ctl 子进程卡顿 5G 图传）。"""
        if self.sim_mode:
            self.step_exposure(delta)
            return True
        if self._exp_async_busy:
            return False
        self._exp_async_busy = True

        def _worker():
            try:
                self.step_exposure(delta)
            finally:
                self._exp_async_busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    def _reader_loop(self):
        while not self._stop_ev.is_set() and self._cap is not None:
            with self._cap_lock:
                ok, frame = self._cap.read() if self._cap is not None else (False, None)
            if not ok or frame is None or getattr(frame, "size", 0) == 0:
                with self._lock:
                    self._read_failures += 1
                self._stop_ev.wait(0.01)
                continue
            now_ts = time.monotonic()
            with self._lock:
                self._latest_frame = frame
                self._latest_ts = now_ts
                self._frame_seq += 1
                self._read_failures = 0

    def inject_test_frame(self, frame, now_t: float = None):
        """测试专用：注入带时间戳的帧，用于零硬件验证 USB 掉线陈旧帧超时保护与帧序号去重。"""
        ts = time.monotonic() if now_t is None else float(now_t)
        with self._lock:
            self._latest_frame = frame
            self._latest_ts = ts
            self._frame_seq += 1
            self._read_failures = 0

    def read_with_meta(self, now_t: float = None):
        """
        读取最新帧及元信息，返回 (frame, frame_seq, age_sec, is_stale)：
          - USB 摄像头掉线/卡死超过 stale_timeout_sec 时强制返回 frame=None 且 is_stale=True，
            彻底杜绝“持续返回断联前旧帧导致绕过空图急停”的实车飞车隐患！
        """
        if self.sim_mode:
            with self._lock:
                self._frame_seq += 1
                seq = self._frame_seq
            return self._make_sim_road_frame(), seq, 0.0, False

        now = time.monotonic() if now_t is None else float(now_t)
        with self._lock:
            if self._latest_frame is None or self._latest_ts is None:
                return None, self._frame_seq, float("inf"), True
            age = max(0.0, now - self._latest_ts)
            if age > self.stale_timeout_sec:
                return None, self._frame_seq, age, True
            return self._latest_frame.copy(), self._frame_seq, age, False

    def read(self, now_t: float = None):
        """读取最新帧；空图或超时陈旧帧返回 None（由调用方执行空图保护）。"""
        frame, _, _, _ = self.read_with_meta(now_t=now_t)
        return frame

    def _make_sim_road_frame(self):
        if np is None:
            return None
        w, h = int(self.width), int(self.height)
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[0 : h // 2, :] = (205, 195, 185)
        frame[h // 2 :, :] = (55, 65, 165)
        if cv2 is not None:
            lx = int(round(w * 0.25))
            rx = int(round(w * 0.75))
            thick = max(4, int(round(w * 10.0 / 640.0)))
            cv2.line(frame, (lx, h // 2), (lx, h - 1), (245, 245, 245), thick)
            cv2.line(frame, (rx, h // 2), (rx, h - 1), (245, 245, 245), thick)
        return frame

    def close(self):
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        with self._cap_lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


class DualCameraManager:
    """统一管理前视摄像头与云台副摄像头。"""

    def __init__(self, cfg: dict, sim_mode: bool = True):
        dev = cfg["devices"]
        cam = cfg["camera"]
        stale_sec = float(cam.get("stale_timeout_sec", 0.35))
        exp_unit = str(cam.get("exposure_unit", "legacy_ev"))
        self.front = _LatestFrameCamera(
            dev_path=dev["cam_front"],
            width=cam["width"],
            height=cam["height"],
            fps=cam["fps"],
            auto_exposure=cam["auto_exposure"],
            manual_exposure=cam["manual_exposure"],
            sim_mode=sim_mode,
            stale_timeout_sec=stale_sec,
            exposure_unit=exp_unit,
        )
        self.gimbal = _LatestFrameCamera(
            dev_path=dev["cam_gimbal"],
            width=cam["width"],
            height=cam["height"],
            fps=cam["fps"],
            auto_exposure=cam["auto_exposure"],
            manual_exposure=cam["manual_exposure"],
            sim_mode=sim_mode,
            stale_timeout_sec=stale_sec,
            exposure_unit=exp_unit,
        )

    def open_all(self) -> bool:
        return self.front.open() and self.gimbal.open()

    def set_qr_low_exposure(self, qr_exposure: int) -> dict:
        return self.gimbal.apply_manual_exposure(qr_exposure)

    def step_qr_exposure(self, delta: int = -1) -> dict:
        return self.gimbal.step_exposure(delta)

    def step_qr_exposure_async(self, delta: int = -1) -> bool:
        return self.gimbal.step_exposure_async(delta)

    def set_gimbal_resolution(self, width: int, height: int) -> tuple:
        return self.gimbal.set_resolution(width, height)

    def close_all(self):
        self.front.close()
        self.gimbal.close()
