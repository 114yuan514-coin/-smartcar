#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6 阶段单向流水线总控状态机（红线 6 防串台 + 初始锁清零核验）
严格单行道推进：
  STAGE_0_REMOTE  -> (TCP 19001 SWITCH_AUTO，不可逆锁死遥控)
  STAGE_1_LAUNCH  -> (仅开蓝挡板三态发车锁，移开后永久退役)
  STAGE_2_ZEBRA   -> (仅开循迹 + 斑马线 <30cm 停满 10.0s 非阻塞播报)
  STAGE_3_TRAFFIC -> (仅开循迹 + 云台抬头 + 光电红绿灯 RED_CONFIRMED->GREEN_GO)
  STAGE_4_CONES   -> (仅开循迹 + 8cm 反色双锥桶最近锁定 + 绕过 2 桶回正)
  STAGE_5_PARKING -> (仅开黄胶带 + 左右格蓝面积判空位 + 编码器定距 90cm)
  STAGE_6_FINISH  -> (一键 4 步：电机归 0 + 云台下俯 QR_PITCH + 降曝光 + 切 1080P@4FPS)
"""

import time

from vision import (
    BlueBoardLauncher,
    LaneTrackerPD,
    ZebraCrossingDetector,
    TrafficLightDetector,
    ConeDetector,
    ParkingZoneDetector,
    NpuHsvDualInsurance,
)


class RacePipelineFSM:
    STAGES = [
        "STAGE_0_REMOTE",
        "STAGE_1_LAUNCH",
        "STAGE_2_ZEBRA",
        "STAGE_3_TRAFFIC",
        "STAGE_4_CONES",
        "STAGE_5_PARKING",
        "STAGE_6_FINISH",
    ]

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ctrl = cfg["control"]
        self.vis_cfg = cfg["vision"]

        self.blue_board = BlueBoardLauncher(cfg)
        self.lane = LaneTrackerPD(cfg)
        self.zebra = ZebraCrossingDetector(cfg)
        self.traffic = TrafficLightDetector(cfg)
        self.cones = ConeDetector(cfg)
        self.parking = ParkingZoneDetector(cfg)
        self.dual_ai = NpuHsvDualInsurance(cfg)

        self.reset_all_flags()

    def reset_all_flags(self):
        """红线 6：发车前一键清零全部状态标志位，严防像 g5g-new 那样忘清 Banma_finish！"""
        self.stage_idx = 0
        self.launch_done = False
        self.zebra_done = False
        self.traffic_done = False
        self.cones_done = False
        self.parking_done = False
        self.finish_actions_done = False

        self.zebra_stopping = False
        self.zebra_stop_start_t = None
        self.zebra_voice_played = False

        self.cones_passed = 0
        self.cone_in_avoid = False
        self.cone_avoid_side = None
        self.last_cone_cx = None
        self.last_cone_bottom_y = 0
        self.cone_recover_until_t = 0.0
        self.cone_park_peek_streak = 0
        self.last_steer_cmd = 0.0

        self.parking_depth_started = False
        self.parking_target_slot = None

        self.blue_board.reset()
        self.lane.reset()
        self.zebra.reset()
        self.traffic.reset()
        self.parking.reset()
        self.dual_ai.reset()

    def audit_initial_flags(self) -> list:
        """发车安检门调用：返回所有未清零的高危标志位。"""
        dirty = []
        checks = {
            "stage_idx": self.stage_idx == 0,
            "launch_done": self.launch_done is False,
            "zebra_done": self.zebra_done is False,
            "traffic_done": self.traffic_done is False,
            "cones_done": self.cones_done is False,
            "parking_done": self.parking_done is False,
            "finish_actions_done": self.finish_actions_done is False,
            "cones_passed": self.cones_passed == 0,
        }
        for name, ok in checks.items():
            if not ok:
                dirty.append(name)
        return dirty

    @property
    def stage(self) -> str:
        return self.STAGES[self.stage_idx]

    def switch_remote_to_auto(self) -> bool:
        """由 TCP 19001 SWITCH_AUTO 触发：仅允许从 STAGE_0_REMOTE 单向切入 STAGE_1_LAUNCH。"""
        if self.stage_idx == 0:
            self.stage_idx = 1
            return True
        return False

    def _advance_stage(self):
        if self.stage_idx < len(self.STAGES) - 1:
            self.stage_idx += 1

    def _smooth_steer(self, target_steer: float) -> float:
        """实车舵机角速度限幅（Slew-Rate Limiter，默认 7.5°/帧 ≈ 150°/s 匹配真实数字舵机，杜绝 35° 单帧猛打）。"""
        lim = float(self.ctrl.get("servo_limit_deg", 30.0))
        max_step = float(self.ctrl.get("max_steer_step_deg", 7.5))
        clamped = max(-lim, min(lim, float(target_steer)))
        delta = clamped - self.last_steer_cmd
        if delta > max_step:
            out_s = self.last_steer_cmd + max_step
        elif delta < -max_step:
            out_s = self.last_steer_cmd - max_step
        else:
            out_s = clamped
        self.last_steer_cmd = out_s
        return out_s

    def _dynamic_speed(self, steer_deg: float, warn_edge: bool, max_v: float = None) -> float:
        """按打舵角动态调速：直道拉满高速，弯道/偏线按比例平滑降速保零压线。"""
        v_top = float(self.ctrl["speed_fast"] if max_v is None else max_v)
        v_slow = float(self.ctrl["speed_slow"])
        if warn_edge:
            return min(v_top, max(v_slow, float(self.ctrl["speed_cruise"]) * 0.72))
        steer_lim = max(1.0, float(self.ctrl["servo_limit_deg"]))
        ratio = min(1.0, abs(float(steer_deg)) / steer_lim)
        return max(v_slow, v_top * (1.0 - 0.55 * ratio))

    def step_auto(self, front_frame, gimbal_frame, trip_distance_cm: float = 0.0,
                  now_t: float = None, sim_events: dict = None) -> dict:
        """
        执行单帧自主决策（全非阻塞设计，严禁卡死主循环）。
        返回动作指令字典：
          {stage, speed, steer, gimbal_pose, play_voice, enter_finish_qr,
           reset_encoder, event_log, need_snapshot}
        """
        now = time.monotonic() if now_t is None else float(now_t)
        sim_events = sim_events or {}
        s = self.stage
        out = {
            "stage": s,
            "speed": 0.0,
            "steer": 0.0,
            "gimbal_pose": None,
            "play_voice": False,
            "enter_finish_qr": False,
            "reset_encoder": False,
            "event_log": None,
            "need_snapshot": False,
        }

        if s == "STAGE_0_REMOTE":
            return out

        # 阶段 1：蓝色挡板三态发车锁（仅开蓝挡板检测器，屏蔽其他一切）
        if s == "STAGE_1_LAUNCH":
            if sim_events.get("board_gone"):
                self.launch_done = True
                self._advance_stage()
                out["event_log"] = "蓝挡板移开(仿真事件) -> 永久关闭发车锁，进入 STAGE_2_ZEBRA"
                return out

            board_state, ratio = self.blue_board.update(front_frame)
            out["speed"] = 0.0
            out["steer"] = 0.0
            if board_state == "GO":
                self.launch_done = True
                self._advance_stage()
                out["event_log"] = f"蓝挡板移开(ratio={ratio:.2f}) -> 永久退役，进入 STAGE_2_ZEBRA"
            return out

        # 阶段 2～5 通用白线循迹 + 动态弯道调速（空图由 LaneTrackerPD 内部保护）
        lane_res = self.lane.process_frame(front_frame)
        base_steer = float(lane_res["steer"])
        base_speed = self._dynamic_speed(base_steer, lane_res["warn_edge"], max_v=float(self.ctrl["speed_fast"]))

        # 阶段 2：斑马线 <30cm 精准停距 + 10.0s 非阻塞播报
        if s == "STAGE_2_ZEBRA":
            if not self.zebra_stopping:
                z_res = self.zebra.update(front_frame)
                if sim_events.get("zebra_at_stop_line") or z_res["at_stop_line"]:
                    self.zebra_stopping = True
                    self.zebra_stop_start_t = now
                    self.zebra_voice_played = True
                    out["speed"] = 0.0
                    out["steer"] = 0.0
                    out["play_voice"] = True
                    out["event_log"] = f"斑马线到位(y={z_res['bottom_y']}) -> 刹停 10s + 非阻塞播报"
                    out["need_snapshot"] = True
                    return out
                if z_res["detected"]:
                    # 分段前瞻减速：远距保中高速，逼近停距线前 40px 切慢档精准刹停（防高速冲过斑马线）
                    stop_y = int(self.vis_cfg["zebra_stop_y"])
                    v_z_far = float(self.ctrl.get("speed_zebra_far", 1.45))
                    out["speed"] = float(self.ctrl["speed_slow"]) if z_res["bottom_y"] >= (stop_y - 40) else min(base_speed, v_z_far)
                else:
                    out["speed"] = base_speed
                out["steer"] = self._smooth_steer(base_steer)
                return out

            elapsed = now - (self.zebra_stop_start_t or now)
            out["speed"] = 0.0
            out["steer"] = 0.0
            self.last_steer_cmd = 0.0
            if sim_events.get("zebra_done") or elapsed >= float(self.vis_cfg["zebra_stop_sec"]):
                self.zebra_done = True
                self.zebra_stopping = False
                self._advance_stage()
                out["gimbal_pose"] = "TRAFFIC_UP"
                out["event_log"] = f"斑马线停满 {elapsed:.1f}s -> 置 zebra_done=True，进入 STAGE_3_TRAFFIC(云台抬头)"
            return out

        # 阶段 3：光电触发式红绿灯全闭环（联动云台抬头 + 防强光假卡死恢复通道）
        if s == "STAGE_3_TRAFFIC":
            tl_frame = gimbal_frame if gimbal_frame is not None else front_frame
            tl_res = self.traffic.update(tl_frame, now_t=now)
            if sim_events.get("green_light") or tl_res["go"]:
                self.traffic_done = True
                self._advance_stage()
                out["gimbal_pose"] = "DRIVE"
                out["speed"] = base_speed
                out["steer"] = self._smooth_steer(base_steer)
                reason = tl_res.get("reason") or "GREEN_CONFIRMED"
                out["event_log"] = f"绿灯放行确认({reason}) -> 云台回正，进入 STAGE_4_CONES"
                return out

            if sim_events.get("red_light") or tl_res["phase"] == "RED_CONFIRMED":
                out["speed"] = 0.0
                out["steer"] = 0.0
                self.last_steer_cmd = 0.0
            else:
                # 尚未触发红灯前以可控中高速逼近（预留足额制动距，不越停车线）
                v_tl_app = float(self.ctrl.get("speed_traffic_approach", 1.65))
                out["speed"] = self._dynamic_speed(base_steer, lane_res["warn_edge"], max_v=v_tl_app)
                out["steer"] = self._smooth_steer(base_steer)
            return out

        # 阶段 4：8cm 反色双锥桶最近锁定 + 单桶锁向 + 距离渐进平滑绕障 + 舵机变化率限幅
        if s == "STAGE_4_CONES":
            v_avoid = float(self.ctrl.get("speed_avoid", 1.30))
            if sim_events.get("cone_passed"):
                self.cones_passed += 1
                self.cone_avoid_side = None
                self.cone_recover_until_t = now + float(self.vis_cfg["cone_recover_sec"])
                if self.cones_passed >= 2:
                    self.cones_done = True
                    self._advance_stage()
                    out["event_log"] = "已绕过 2 个锥桶 -> 解锁进入 STAGE_5_PARKING"
                    return out

            if now < self.cone_recover_until_t:
                out["speed"] = min(base_speed, v_avoid)
                out["steer"] = self._smooth_steer(base_steer)
                return out

            nearest_cone = self.cones.detect_nearest(
                front_frame,
                left_line_x=lane_res["left_x"],
                right_line_x=lane_res["right_x"],
                row_edges=lane_res.get("row_edges"),
            )
            # 检测是否刚刚越过近处第 1 桶（标定行号来自 JSON，绝不写死）
            cone_start_y = int(self.vis_cfg.get("cone_avoid_start_y", 252))
            cone_full_y = int(self.vis_cfg.get("cone_avoid_full_y", 284))
            cone_passed_y = int(self.vis_cfg.get("cone_passed_min_y", 325))
            passed_now = False
            if self.cone_in_avoid and self.last_cone_bottom_y >= cone_passed_y:
                if nearest_cone is None or (nearest_cone["bottom_y"] < self.last_cone_bottom_y - 55):
                    passed_now = True

            if passed_now:
                self.cone_in_avoid = False
                self.cone_avoid_side = None
                self.last_cone_cx = None
                self.last_cone_bottom_y = 0
                self.cones_passed += 1
                self.cone_recover_until_t = now + float(self.vis_cfg["cone_recover_sec"])
                out["event_log"] = f"绕过第 {self.cones_passed}/2 个锥桶，进入平滑回正窗口"
                if self.cones_passed >= 2:
                    self.cones_done = True
                    self._advance_stage()
                    out["event_log"] = "已绕过 2/2 个锥桶 -> 解锁进入 STAGE_5_PARKING"
                out["speed"] = min(base_speed, v_avoid)
                out["steer"] = self._smooth_steer(base_steer)
                return out

            # 距离渐进式平滑引入绕障（起止行号全来自 JSON 标定 + 相对车道中心锁向 + 连续性防串锁）
            if nearest_cone is not None and nearest_cone["bottom_y"] >= cone_start_y:
                self.cone_park_peek_streak = 0
                lane_cx = float(lane_res["center"])
                # 若锁定目标横向位置突变 > 75px（说明切换到了新目标），立即释放旧绕向重判，防串锁！
                if self.last_cone_cx is not None and abs(float(nearest_cone["cx"]) - self.last_cone_cx) > 75.0:
                    self.cone_avoid_side = None
                if not self.cone_in_avoid or self.cone_avoid_side is None:
                    if abs(float(nearest_cone["cx"]) - lane_cx) >= 8.0 or nearest_cone["bottom_y"] >= (cone_start_y + 12):
                        self.cone_avoid_side = self.cones.choose_avoid_side(nearest_cone, lane_center_x=lane_cx)
                self.cone_in_avoid = True
                self.last_cone_cx = float(nearest_cone["cx"])
                self.last_cone_bottom_y = max(self.last_cone_bottom_y, int(nearest_cone["bottom_y"]))
                target_x = self.cones.compute_avoid_target_x(
                    nearest_cone,
                    left_line_x=lane_res["left_x"],
                    right_line_x=lane_res["right_x"],
                    locked_side=self.cone_avoid_side,
                    lane_center_x=lane_cx,
                )
                avoid_err = target_x - (int(self.cfg["camera"]["width"]) // 2)
                raw_avoid_steer = float(self.ctrl["kp"]) * avoid_err
                span_y = max(12.0, float(cone_full_y - cone_start_y))
                t_blend = max(0.0, min(1.0, (float(nearest_cone["bottom_y"]) - float(cone_start_y)) / span_y))
                alpha = t_blend * t_blend * (3.0 - 2.0 * t_blend)  # S 型平滑权重
                blended_steer = (1.0 - alpha) * base_steer + alpha * raw_avoid_steer
                out["speed"] = v_avoid if alpha >= 0.25 else min(base_speed, (base_speed + v_avoid) * 0.5)
                out["steer"] = self._smooth_steer(blended_steer)
                return out

            # 实车防卡关双线索兜底：若已过至少 1 桶且当前无活跃避障，连续 3 帧同时看到 4 号区细黄线+蓝板则解锁进 STAGE_5
            if self.cones_passed >= 1 and not self.cone_in_avoid:
                if self.parking.peek_parking_zone(front_frame, row_edges=lane_res.get("row_edges")):
                    self.cone_park_peek_streak += 1
                    if self.cone_park_peek_streak >= 3:
                        self.cones_done = True
                        self._advance_stage()
                        out["event_log"] = "检测到4号停车区双线索(黄线+蓝板) -> 防漏计桶兜底解锁 STAGE_5_PARKING"
                else:
                    self.cone_park_peek_streak = 0

            out["speed"] = base_speed
            out["steer"] = self._smooth_steer(base_steer)
            return out

        # 阶段 5：4 号区黄胶带入口 + 左右半格蓝面积判空位 + 编码器定距入库
        if s == "STAGE_5_PARKING":
            v_park = float(self.ctrl.get("speed_parking", 1.10))
            if not self.parking_depth_started:
                p_res = self.parking.update(front_frame, row_edges=lane_res.get("row_edges"))
                if sim_events.get("parking_entry"):
                    self.parking_depth_started = True
                    self.parking_target_slot = sim_events.get("slot") or p_res["slot"] or "RIGHT"
                    out["reset_encoder"] = True
                    out["speed"] = v_park
                    out["steer"] = self._smooth_steer(10.0 if self.parking_target_slot == "RIGHT" else -10.0)
                    out["event_log"] = f"识别4号区入口 -> 选空位[{self.parking_target_slot}]，清零编码器开始定距入库"
                    out["need_snapshot"] = True
                    return out

                if p_res["entry_found"]:
                    self.parking_target_slot = p_res["slot"] or "RIGHT"
                    offset_px = 0.48 * self.lane.half_width * (1.0 if self.parking_target_slot == "RIGHT" else -1.0)
                    slot_target_x = lane_res["center"] + offset_px
                    slot_err = slot_target_x - (int(self.cfg["camera"]["width"]) // 2)
                    slot_steer = max(-20.0, min(20.0, float(self.ctrl["kp"]) * slot_err))
                    if p_res["entry_crossed"]:
                        self.parking_depth_started = True
                        out["reset_encoder"] = True
                        out["event_log"] = f"入口黄线过底边 -> 锁定空位[{self.parking_target_slot}]，清零编码器开始定距入库"
                        out["need_snapshot"] = True
                    out["speed"] = v_park
                    out["steer"] = self._smooth_steer(slot_steer)
                    return out

                # 尚未看到 4 号区入口黄线前保持高速巡航，不白白浪费时间！
                out["speed"] = base_speed
                out["steer"] = self._smooth_steer(base_steer)
                return out

            if sim_events.get("parked_in_free_slot") or self.parking.reached_target_depth(trip_distance_cm):
                self.parking_done = True
                self._advance_stage()
                out["speed"] = 0.0
                out["steer"] = 0.0
                self.last_steer_cmd = 0.0
                out["enter_finish_qr"] = True
                out["event_log"] = f"编码器定距入库完成({trip_distance_cm:.1f}cm) -> 进入 STAGE_6_FINISH 一键高清扫码！"
                out["need_snapshot"] = True
                return out

            # 定距入库期间持续对准无挡板半格车位中线 (lane_center ± 0.48*half_width)
            offset_px = 0.48 * self.lane.half_width * (1.0 if self.parking_target_slot == "RIGHT" else -1.0)
            slot_target_x = lane_res["center"] + offset_px
            slot_err = slot_target_x - (int(self.cfg["camera"]["width"]) // 2)
            out["speed"] = float(self.ctrl.get("speed_parking_final", self.ctrl["speed_slow"]))
            out["steer"] = self._smooth_steer(max(-18.0, min(18.0, float(self.ctrl["kp"]) * slot_err)))
            return out

        # 阶段 6：FINISH 锁死电机 0 + 云台下俯 QR_PITCH + 降曝光 + 1080P@4FPS 高清扫码
        out["speed"] = 0.0
        out["steer"] = 0.0
        if not self.finish_actions_done:
            self.finish_actions_done = True
            out["enter_finish_qr"] = True
        return out
