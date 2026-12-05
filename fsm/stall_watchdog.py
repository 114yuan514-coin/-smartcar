#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全程停滞防 20s 判负看门狗（红线 7 之二）
规则依据：赛道中停止运行超过 20s 直接计比赛失败（0分）。
  - 仅豁免：STAGE_1_LAUNCH (WAIT_BOARD / BOARD_READY 等裁判移板) 与 STAGE_6_FINISH (已完赛扫码)；
  - STAGE_0_REMOTE 停滞超 10.0s 发出强告警（提示操作手避免原地卡死）；
  - 自主运行各阶段速度归零超 16.0s（提前 4s 留余量）强制低速脱困！
"""

import time


class StallWatchdog:
    EXEMPT_STATES = ("WAIT_BOARD", "BOARD_READY", "STAGE_1_LAUNCH", "STAGE_6_FINISH", "FINISH")

    def __init__(self, max_auto_stop_sec: float = 16.0, remote_warn_sec: float = 10.0):
        self.max_auto_stop_sec = float(max_auto_stop_sec)
        self.remote_warn_sec = float(remote_warn_sec)
        self.reset()

    def reset(self):
        self.stop_start_t = None

    def check(self, current_speed: float, stage_name: str, now_t: float = None):
        """
        返回 (action, stopped_sec)
          - "OK"           : 正常行驶或在豁免阶段
          - "REMOTE_WARN"  : 遥控阶段静止超过 remote_warn_sec
          - "FORCE_ESCAPE" : 自主阶段静止达到 max_auto_stop_sec -> 强制低速脱困！
        """
        now = time.monotonic() if now_t is None else float(now_t)

        if stage_name in self.EXEMPT_STATES or abs(current_speed) > 1e-3:
            self.stop_start_t = None
            return "OK", 0.0

        if self.stop_start_t is None:
            self.stop_start_t = now
            return "OK", 0.0

        stopped_sec = max(0.0, now - self.stop_start_t)
        if stage_name in ("STAGE_0_REMOTE", "REMOTE"):
            if stopped_sec >= self.remote_warn_sec:
                return "REMOTE_WARN", stopped_sec
            return "OK", stopped_sec

        if stopped_sec >= self.max_auto_stop_sec:
            return "FORCE_ESCAPE", stopped_sec
        return "OK", stopped_sec
