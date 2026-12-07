#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
底盘驱动抽象层（250W 无刷电调油门 + 阿克曼转向舵机）
严格遵循红线 3：舵机底层函数 set_steer() 内部强制机械限幅 clip，绝不扫齿！
"""


import threading


class ChassisDriver:
    """统一底盘驱动：sim 模式仅更新状态，real 模式在阶段 2 对接小豚 XT-NetRC 底层协议（线程安全）。"""

    def __init__(self, cfg: dict, sim_mode: bool = True):
        ctrl = cfg["control"]
        self.sim_mode = sim_mode
        self.port = cfg["devices"].get("chassis_port", "/dev/chassis_port")
        self.servo_center = float(ctrl["servo_center"])
        self.servo_limit_deg = abs(float(ctrl["servo_limit_deg"]))
        self.max_speed = float(ctrl.get("speed_fast", 1.5))

        self._io_lock = threading.Lock()
        self.current_speed = 0.0
        self.current_steer = 0.0
        self.hardware_steer_angle = self.servo_center
        self.command_count = 0

    def _set_steer_unlocked(self, steer_deg: float) -> float:
        clamped = max(-self.servo_limit_deg, min(self.servo_limit_deg, float(steer_deg)))
        self.current_steer = clamped
        self.hardware_steer_angle = self.servo_center + clamped
        if not self.sim_mode:
            self._send_real_steer(self.hardware_steer_angle)
        return clamped

    def _set_speed_unlocked(self, speed_mps: float) -> float:
        clamped = max(-self.max_speed, min(self.max_speed, float(speed_mps)))
        self.current_speed = clamped
        if not self.sim_mode:
            self._send_real_speed(clamped)
        return clamped

    def set_steer(self, steer_deg: float) -> float:
        """
        设置相对中值的转向角（正=右转，负=左转）。
        红线 3：函数内部强制 clip 限幅，防止任何上层异常把舵机打死扫齿！
        """
        with self._io_lock:
            return self._set_steer_unlocked(steer_deg)

    def set_speed(self, speed_mps: float) -> float:
        """设置底盘油门速度（m/s），内部限幅到 [-max_speed, max_speed]。"""
        with self._io_lock:
            return self._set_speed_unlocked(speed_mps)

    def drive(self, speed_mps: float, steer_deg: float):
        """同时下发油门与舵机指令（原子加锁，防止多线程串口粘包或指令覆盖）。"""
        with self._io_lock:
            s = self._set_speed_unlocked(speed_mps)
            a = self._set_steer_unlocked(steer_deg)
            self.command_count += 1
            return s, a

    def emergency_stop(self):
        """安全急停：油门与转角立即归零。"""
        return self.drive(0.0, 0.0)

    def _send_real_speed(self, speed_mps: float):
        """[实车对接接口 - 阶段2填入附录B] 替换为 XT-NetRC 串口帧 / ROS /cmd_vel 下发。"""
        _ = speed_mps

    def _send_real_steer(self, hw_angle: float):
        """[实车对接接口 - 阶段2填入附录B] 替换为 XT-NetRC 转向舵机下发接口。"""
        _ = hw_angle
