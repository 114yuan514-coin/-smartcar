#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 H：4 号停车区远程微信扫码 (+5 分) 云台轻量居中对准 + 过曝自降曝保护
设计原则：
  - 仅在 STAGE_6_FINISH（底盘电机已永久锁死为 0）运行，只微调二自由度云台，100% 合规；
  - 使用 OpenCV 原生轻量 QRCodeDetector.detect()（仅定位 3 个回字框，约 3~5ms，不依赖联网解码）；
  - 全部微调严格限制在对应车位预设角 ±15° 内，绝不盲扫跑偏；
  - 若连续 >=2.0s 未检出二维码，执行小步长有界扫描；若二维码亮区 P95 > 235 自动降曝光防泛白。
"""

import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class QrGimbalAligner:
    SCAN_OFFSETS = [
        (0.0, 0.0),
        (-6.0, 0.0),
        (+6.0, 0.0),
        (-12.0, 0.0),
        (+12.0, 0.0),
        (0.0, -4.0),
        (0.0, +4.0),
        (-8.0, -4.0),
        (+8.0, -4.0),
    ]

    def __init__(self, cfg: dict):
        g = cfg.get("gimbal", {})
        self.max_offset_deg = float(g.get("qr_max_adjust_deg", 15.0))
        self.deadband_norm = float(g.get("qr_deadband_norm", 0.06))
        self.kp_yaw = float(g.get("qr_kp_yaw_deg", 10.0))
        self.kp_pitch = float(g.get("qr_kp_pitch_deg", 8.0))
        self.search_delay_sec = float(g.get("qr_search_delay_sec", 2.0))
        self.search_step_sec = float(g.get("qr_search_step_sec", 0.8))
        self.overexp_p95_thresh = float(g.get("qr_overexp_p95", 238.0))
        self.max_exp_steps = int(g.get("qr_max_exp_steps", 3))
        self._qr = cv2.QRCodeDetector() if cv2 is not None else None
        self.reset()

    def reset(self):
        self.entered_t = None
        self.last_found_t = None
        self.last_scan_step_t = None
        self.scan_idx = 0
        self.cur_yaw_off = 0.0
        self.cur_pitch_off = 0.0
        self.locked = False
        self.exp_steps_used = 0
        self.last_exp_step_t = None
        self.last_qr_center = None

    def _detect_qr_center(self, frame):
        if self._qr is None or frame is None or getattr(frame, "size", 0) == 0:
            return None, None
        h, w = frame.shape[:2]
        # 1080P 下先缩放到宽 640 做定位加速（<5ms），输出归一化中心坐标
        if w > 640:
            scale = 640.0 / float(w)
            small = cv2.resize(frame, (640, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        else:
            small = frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        sh, sw = gray.shape[:2]
        try:
            ok, pts = self._qr.detect(gray)
        except cv2.error:
            ok, pts = False, None
        if ok and pts is not None and len(pts) > 0:
            quad = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
            cx = float(np.mean(quad[:, 0]))
            cy = float(np.mean(quad[:, 1]))
            x1 = max(0, int(np.min(quad[:, 0])))
            y1 = max(0, int(np.min(quad[:, 1])))
            x2 = min(sw, int(np.max(quad[:, 0])))
            y2 = min(sh, int(np.max(quad[:, 1])))
            roi_gray = gray[y1:y2, x1:x2] if (x2 > x1 + 4 and y2 > y1 + 4) else gray
            p95 = float(np.percentile(roi_gray, 95))
            return (cx / float(sw), cy / float(sh)), p95
        p95 = float(np.percentile(gray[sh // 4 : (3 * sh) // 4, sw // 4 : (3 * sw) // 4], 95))
        return None, p95

    def update(self, frame, now_t: float = None) -> dict:
        now = time.monotonic() if now_t is None else float(now_t)
        if self.entered_t is None:
            self.entered_t = now
            self.last_found_t = now

        center_norm, p95 = self._detect_qr_center(frame)
        dyaw = 0.0
        dpitch = 0.0
        step_down_exp = False

        if center_norm is not None:
            self.last_found_t = now
            self.last_qr_center = center_norm
            err_x = center_norm[0] - 0.5
            err_y = center_norm[1] - 0.5
            if abs(err_x) > self.deadband_norm:
                raw_dy = max(-3.5, min(3.5, self.kp_yaw * err_x))
                new_y = max(-self.max_offset_deg, min(self.max_offset_deg, self.cur_yaw_off + raw_dy))
                dyaw = new_y - self.cur_yaw_off
                self.cur_yaw_off = new_y
            if abs(err_y) > self.deadband_norm:
                # 画面下方 (err_y > 0) 需云台继续低头 (pitch 减小)
                raw_dp = max(-3.0, min(3.0, -self.kp_pitch * err_y))
                new_p = max(-self.max_offset_deg, min(self.max_offset_deg, self.cur_pitch_off + raw_dp))
                dpitch = new_p - self.cur_pitch_off
                self.cur_pitch_off = new_p
            self.locked = (abs(err_x) <= self.deadband_norm and abs(err_y) <= self.deadband_norm)
        else:
            self.locked = False
            miss_sec = now - (self.last_found_t if self.last_found_t is not None else now)
            if miss_sec >= self.search_delay_sec:
                if self.last_scan_step_t is None or (now - self.last_scan_step_t) >= self.search_step_sec:
                    self.last_scan_step_t = now
                    self.scan_idx = (self.scan_idx + 1) % len(self.SCAN_OFFSETS)
                    ty, tp = self.SCAN_OFFSETS[self.scan_idx]
                    ty = max(-self.max_offset_deg, min(self.max_offset_deg, ty))
                    tp = max(-self.max_offset_deg, min(self.max_offset_deg, tp))
                    dyaw = ty - self.cur_yaw_off
                    dpitch = tp - self.cur_pitch_off
                    self.cur_yaw_off = ty
                    self.cur_pitch_off = tp

        # 二维码区域强光泛白过曝保护（节流 1.2s 一次，最多降 3 档）
        if p95 is not None and p95 >= self.overexp_p95_thresh and self.exp_steps_used < self.max_exp_steps:
            if self.last_exp_step_t is None or (now - self.last_exp_step_t) >= 1.2:
                self.last_exp_step_t = now
                self.exp_steps_used += 1
                step_down_exp = True

        return {
            "found": center_norm is not None,
            "locked": self.locked,
            "center_norm": center_norm,
            "delta_yaw_deg": round(dyaw, 2),
            "delta_pitch_deg": round(dpitch, 2),
            "step_down_exposure": step_down_exp,
            "p95": round(float(p95), 1) if p95 is not None else 0.0,
        }
