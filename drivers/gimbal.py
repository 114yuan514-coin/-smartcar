#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""二自由度云台预设角控制：默认巡航 / 红绿灯抬头破40cm盲区 / 4号区左右车位独立扫码角与轻量微调。"""


class GimbalDriver:
    def __init__(self, cfg: dict, sim_mode: bool = True):
        self.sim_mode = sim_mode
        g = cfg["gimbal"]
        self.yaw_center = float(g["yaw_center_deg"])
        self.drive_pitch = float(g["drive_pitch_deg"])
        self.traffic_pitch_up = float(g["traffic_pitch_up_deg"])
        self.qr_pitch = float(g["qr_pitch_deg"])
        # 左右车位独立收款码预设角（未单独配置时自动回退到中心俯角）
        self.qr_yaw_left = float(g.get("qr_yaw_left_deg", self.yaw_center - 6.0))
        self.qr_yaw_right = float(g.get("qr_yaw_right_deg", self.yaw_center + 6.0))
        self.qr_pitch_left = float(g.get("qr_pitch_left_deg", self.qr_pitch))
        self.qr_pitch_right = float(g.get("qr_pitch_right_deg", self.qr_pitch))

        self.current_yaw = self.yaw_center
        self.current_pitch = self.drive_pitch

    def set_angles(self, yaw_deg: float, pitch_deg: float):
        """云台双轴限幅保护（±90° 机械安全范围）。"""
        self.current_yaw = max(-90.0, min(90.0, float(yaw_deg)))
        self.current_pitch = max(-90.0, min(90.0, float(pitch_deg)))
        if not self.sim_mode:
            self._send_real_gimbal(self.current_yaw, self.current_pitch)
        return self.current_yaw, self.current_pitch

    def nudge_angles(self, delta_yaw_deg: float, delta_pitch_deg: float):
        """在当前角度基础上叠加有界增量微调（供 STAGE_6_FINISH 扫码居中闭环调用）。"""
        return self.set_angles(
            self.current_yaw + float(delta_yaw_deg),
            self.current_pitch + float(delta_pitch_deg),
        )

    def pose_drive(self):
        return self.set_angles(self.yaw_center, self.drive_pitch)

    def pose_traffic_light(self):
        """进入红绿灯阶段抬头，解决 40cm 高度仰角盲区。"""
        return self.set_angles(self.yaw_center, self.traffic_pitch_up)

    def pose_qr_scan(self, slot: str = None):
        """进入 4 号区 FINISH 阶段按实际入库车位 (LEFT / RIGHT) 精准对准对应付款码。"""
        slot_u = str(slot).upper() if slot else ""
        if slot_u == "LEFT":
            return self.set_angles(self.qr_yaw_left, self.qr_pitch_left)
        if slot_u == "RIGHT":
            return self.set_angles(self.qr_yaw_right, self.qr_pitch_right)
        return self.set_angles(self.yaw_center, self.qr_pitch)

    def _send_real_gimbal(self, yaw_deg: float, pitch_deg: float):
        """[实车对接接口 - 阶段2填入附录B] 替换为 XT-NetRC 二自由度云台舵机协议。"""
        _ = (yaw_deg, pitch_deg)
