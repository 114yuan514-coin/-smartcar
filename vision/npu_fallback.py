#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6 TOPS NPU (RKNN 轻量 YOLO) + 传统 HSV 无感降级双保险控制器
  - 若 AI 单帧耗时 > max_ai_infer_ms (默认 80ms) 或连续 2 帧推理异常，自动永久降级为 HSV 保底完赛；
  - 现场也可在 JSON 中直接设 vision.mode = "HSV" 强制纯 HSV 运行。
"""


class NpuHsvDualInsurance:
    def __init__(self, cfg: dict):
        v = cfg["vision"]
        self.cfg_mode = v.get("mode", "AUTO").upper()
        self.max_infer_ms = float(v.get("max_ai_infer_ms", 80.0))
        self.reset()

    def reset(self):
        self.active_backend = "HSV_FALLBACK" if self.cfg_mode == "HSV" else "AI_NPU"
        self.abnormal_streak = 0

    def select_output(self, ai_ok: bool, infer_ms: float, ai_result, hsv_result):
        if self.active_backend == "HSV_FALLBACK":
            return "HSV_FALLBACK", hsv_result, False

        if (not ai_ok) or (infer_ms > self.max_infer_ms):
            self.abnormal_streak += 1
            if self.abnormal_streak >= 2:
                self.active_backend = "HSV_FALLBACK"
                return "HSV_FALLBACK", hsv_result, True  # True 表示本帧刚刚发生降级事件
            return "AI_NPU_TEMP_HSV", hsv_result, False

        self.abnormal_streak = 0
        return "AI_NPU", ai_result, False
