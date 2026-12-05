#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""二自由度云台预设角控制：默认巡航 / 红绿灯抬头破40cm盲区 / 4号区扫码俯角。"""


class GimbalDriver:
    def __init__(self, cfg: dict, sim_mode: bool = True):
        self.sim_mode = sim_mode
        g = cfg["gimbal"]
        self.yaw_center = float(g["yaw_center_deg"])
        self.drive_pitch = float(g["drive_pitch_deg"])
        self.traffic_pitch_up = float(g["traffic_pitch_up_deg"])
        self.qr_pitch = float(g["qr_pitch_deg"])

        self.current_yaw = self.yaw_center
        self.current_pitch = self.drive_pitch

    def set_angles(self, yaw_deg: float, pitch_deg: float):
        """云台双轴限幅保护（±90° 机械安全范围）。"""
        self.current_yaw = max(-90.0, min(90.0, float(yaw_deg)))
        self.current_pitch = max(-90.0, min(90.0, float(pitch_deg)))
        if not self.sim_mode:
            self._send_real_gimbal(self.current_yaw, self.current_pitch)
        return self.current_yaw, self.current_pitch

    def pose_drive(self):
        return self.set_angles(self.yaw_center, self.drive_pitch)

    def pose_traffic_light(self):
        """进入红绿灯阶段抬头，解决 40cm 高度仰角盲区。"""
        return self.set_angles(self.yaw_center, self.traffic_pitch_up)

    def pose_qr_scan(self):
        """进入 4 号区 FINISH 阶段一键下俯对准收款二维码。"""
        return self.set_angles(self.yaw_center, self.qr_pitch)

    def _send_real_gimbal(self, yaw_deg: float, pitch_deg: float):
        """[实车对接接口 - 阶段2填入附录B] 替换为 XT-NetRC 二自由度云台舵机协议。"""
        _ = (yaw_deg, pitch_deg)
