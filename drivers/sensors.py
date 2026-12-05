#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
传感器抽象层：200Hz IMU + 车轮编码器定距
编码器测距公式：distance_cm = (pulses / pulses_per_rev) * wheel_circumference_cm
"""


class ImuEncoderSensors:
    """IMU 与编码器抽象；阶段 2 到车后填入实车标定值（推车 2 米反算最准）。"""

    def __init__(self, cfg: dict, sim_mode: bool = True):
        self.sim_mode = sim_mode
        self.imu_port = cfg["devices"].get("imu_port", "/dev/imu_port")
        park = cfg["parking"]
        self.wheel_circumference_cm = float(park["wheel_circumference_cm"])
        self.pulses_per_rev = float(park["pulses_per_rev"])

        self.yaw_bias_deg = 0.0
        self.yaw_deg = 0.0
        self._pulse_zero = 0
        self._total_pulses = 0

    def calibrate_imu_bias(self, samples: list = None) -> float:
        """静止零偏校准：发车前原地静止采集均值作为航向零偏。"""
        if samples:
            self.yaw_bias_deg = sum(samples) / len(samples)
        else:
            self.yaw_bias_deg = 0.0
        return self.yaw_bias_deg

    def reset_encoder_trip(self):
        """清零分段计程起点（如 4 号区入口黄线滑出画面底边瞬间调用）。"""
        self._pulse_zero = self._total_pulses

    def add_sim_pulses(self, delta_pulses: int):
        """仿真模式注入编码器脉冲增量。"""
        self._total_pulses += int(delta_pulses)

    def read_trip_pulses(self) -> int:
        if not self.sim_mode:
            self._total_pulses = self._read_real_pulses()
        return max(0, self._total_pulses - self._pulse_zero)

    def read_trip_distance_cm(self) -> float:
        pulses = self.read_trip_pulses()
        if self.pulses_per_rev <= 0:
            return 0.0
        return (pulses / self.pulses_per_rev) * self.wheel_circumference_cm

    def read_yaw_deg(self) -> float:
        if not self.sim_mode:
            self.yaw_deg = self._read_real_yaw()
        return self.yaw_deg - self.yaw_bias_deg

    def _read_real_pulses(self) -> int:
        """[实车对接接口 - 阶段2填入附录B] 读取 XT-NetRC 底盘编码器累计脉冲。"""
        return self._total_pulses

    def _read_real_yaw(self) -> float:
        """[实车对接接口 - 阶段2填入附录B] 读取 200Hz IMU 航向角。"""
        return self.yaw_deg
