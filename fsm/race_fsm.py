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
    AsyncNpuDetector,
    QrGimbalAligner,
)


class RacePipelineFSM:
    REF_DT = 0.05  # 20Hz 标定基准周期，用于跨频率 dt 归一化舵机角速度限幅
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
        self.npu_detector = AsyncNpuDetector(cfg)
        self.qr_align = QrGimbalAligner(cfg)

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
        self.zebra_exit_until_t = 0.0
        self.zebra_exit_yaw_deg = None
        self.zebra_voice_played = False

        self.cones_passed = 0
        self.cone_in_avoid = False
        self.cone_avoid_side = None
        self.last_cone_cx = None
        self.last_cone_bottom_y = 0
        self.cone_pass_miss_streak = 0
        self.cone_recover_until_t = 0.0
        self.cone_park_peek_streak = 0
        self.last_steer_cmd = 0.0
        self._last_step_t = None
        self._escape_until_t = 0.0

        self.parking_depth_started = False
        self.parking_depth_start_t = None
        self.parking_depth_timeout_fallback = False
        self.parking_target_slot = None
        self.parking_lock_yaw_deg = None
        self.track_heading_yaw_deg = None
        self.tl_seen_near = False
        self.tl_lost_after_near_frames = 0
        self.bg_calibrated = False

        self.blue_board.reset()
        self.lane.reset()
        self.zebra.reset()
        self.traffic.reset()
        self.parking.reset()
        self.dual_ai.reset()
        self.qr_align.reset()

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
        """由 TCP 19001 SWITCH_AUTO 触发：单向切入 STAGE_1_LAUNCH，并锁定 2 号区直道最近 15 帧空跑道中位数基线。"""
        if self.stage_idx == 0:
            self.blue_board.finalize_background_calibration()
            self.bg_calibrated = True
            self.stage_idx = 1
            return True
        return False

    def _advance_stage(self):
        if self.stage_idx < len(self.STAGES) - 1:
            self.stage_idx += 1

    def _smooth_steer(self, target_steer: float, dt: float = None) -> float:
        """
        实车舵机角速度限幅（按物理时间 dt 计算的 Slew-Rate Limiter）：
        默认 150°/s（兼容 max_steer_step_deg=7.5° @ 20Hz），在 20Hz/30Hz/50Hz 下角速度上限完全一致，杜绝猛打扫齿。
        """
        lim = float(self.ctrl.get("servo_limit_deg", 30.0))
        dt_eff = self.REF_DT if dt is None else max(0.005, min(0.25, float(dt)))
        if "max_steer_rate_deg_s" in self.ctrl:
            max_rate = float(self.ctrl["max_steer_rate_deg_s"])
        else:
            max_rate = float(self.ctrl.get("max_steer_step_deg", 7.5)) / self.REF_DT
        max_step = max(0.5, max_rate * dt_eff)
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

    def handle_stall_escape(self, now_t: float = None) -> dict:
        """
        统一 16s 自主停滞防 20s 判负脱困策略（实车 main.py / 仿真 sim_runner / 3D / ROS2 唯一入口）：
          - 阶段 3 红绿灯硬件卡死：置 traffic_done=True 推进至 STAGE_4_CONES 并回正云台，避免下一帧立即重新刹停；
          - 阶段 2 斑马线异常卡死：结束驻停推进至 STAGE_3_TRAFFIC 并抬头云台；
          - 其余自主阶段：建立持续脱困窗口（默认 0.8s），避免单帧低速脉冲原地抽搐。
        """
        now = time.monotonic() if now_t is None else float(now_t)
        esc_v = float(self.ctrl["speed_escape"])
        hold_sec = float(self.ctrl.get("stall_escape_hold_sec", 0.80))
        self._escape_until_t = now + hold_sec

        gimbal_pose = None
        prev_stage = self.stage
        detail = f"自主停滞触发脱困 v={esc_v:.2f}m/s (保持 {hold_sec:.1f}s)"

        if prev_stage == "STAGE_3_TRAFFIC":
            self.traffic_done = True
            self._advance_stage()
            gimbal_pose = "DRIVE"
            detail = f"红绿灯停滞脱困 -> 强制推进至 {self.stage} + 云台回正 (v={esc_v:.2f}m/s)"
        elif prev_stage == "STAGE_2_ZEBRA" and self.zebra_stopping:
            self.zebra_done = True
            self.zebra_stopping = False
            self._advance_stage()
            gimbal_pose = "TRAFFIC_UP"
            detail = f"斑马线停滞脱困 -> 强制推进至 {self.stage} + 云台抬头 (v={esc_v:.2f}m/s)"

        return {
            "stage": self.stage,
            "prev_stage": prev_stage,
            "speed": esc_v,
            "steer": 0.0,
            "gimbal_pose": gimbal_pose,
            "event_log": detail,
        }

    def _dynamic_speed(self, steer_deg: float, warn_edge: bool, max_v: float = None) -> float:
        """按打舵角动态调速：直道拉满高速，弯道/偏线按比例平滑降速保零压线。"""
        v_top = float(self.ctrl["speed_fast"] if max_v is None else max_v)
        v_slow = float(self.ctrl["speed_slow"])
        if warn_edge:
            return min(v_top, max(v_slow, float(self.ctrl["speed_cruise"]) * 0.72))
        steer_lim = max(1.0, float(self.ctrl["servo_limit_deg"]))
        ratio = min(1.0, abs(float(steer_deg)) / steer_lim)
        return max(v_slow, v_top * (1.0 - 0.55 * ratio))

    def smooth_remote_steer(self, target_steer: float, dt: float = None) -> float:
        """遥控阶段舵机角速度限幅（与自主阶段共用同一物理限幅器，防止猛打扫齿并保证切自主首帧舵角无缝衔接）。"""
        return self._smooth_steer(target_steer, dt=dt)

    def sample_blue_board_bg(self, frame, now_t: float = None) -> float:
        """STAGE_0_REMOTE 驶入 2 号区直道途中持续采集未插板空跑道样本（仅收录 <0.6*on_thresh 的安全帧）。"""
        if frame is None or self.stage != "STAGE_0_REMOTE":
            return self.blue_board.off_thresh
        return self.blue_board.record_background_sample(frame, now_t=now_t)

    def calibrate_blue_board_bg(self, empty_frame) -> float:
        """兼容单帧即时标定接口：对着空跑道采样更新蓝挡板底噪 bg_ratio，防止蓝底跑道串色卡死。"""
        if empty_frame is None:
            return self.blue_board.off_thresh
        thresh = self.blue_board.calibrate_background(empty_frame)
        self.bg_calibrated = True
        return thresh

    @staticmethod
    def _wrap_angle_deg(deg: float) -> float:
        while deg > 180.0:
            deg -= 360.0
        while deg < -180.0:
            deg += 360.0
        return deg

    def step_auto(self, front_frame, gimbal_frame, trip_distance_cm: float = 0.0,
                  now_t: float = None, sim_events: dict = None, dt: float = None,
                  yaw_deg: float = None) -> dict:
        """
        执行单帧自主决策（全非阻塞设计，严禁卡死主循环）。
        支持显式传入物理时间步长 dt，未传时自动基于 now_t 差分计算（确保 20Hz/30Hz/50Hz 物理行为一致）。
        返回动作指令字典：
          {stage, speed, steer, gimbal_pose, play_voice, enter_finish_qr,
           reset_encoder, event_log, need_snapshot}
        """
        now = time.monotonic() if now_t is None else float(now_t)
        if dt is not None:
            dt_eff = max(0.005, min(0.25, float(dt)))
        elif self._last_step_t is not None:
            delta_t = now - self._last_step_t
            dt_eff = delta_t if (0.005 <= delta_t <= 0.25) else self.REF_DT
        else:
            dt_eff = self.REF_DT
        self._last_step_t = now
        sim_events = sim_events or {}
        s = self.stage
        out = {
            "stage": s,
            "speed": 0.0,
            "steer": 0.0,
            "gimbal_pose": None,
            "qr_slot": self.parking_target_slot,
            "gimbal_delta": None,
            "qr_exposure_step": False,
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

        # 阶段 2～5 通用白线循迹 + 动态弯道调速（仅在定距入库贴边行驶时放宽近边门限，前瞻阶段严守防跨道保护！）
        lane_res = self.lane.process_frame(
            front_frame, dt=dt_eff, allow_close_edge=(s == "STAGE_5_PARKING" and self.parking_depth_started)
        )
        raw_lane_steer = float(lane_res["steer"])
        base_speed = self._dynamic_speed(raw_lane_steer, lane_res["warn_edge"], max_v=float(self.ctrl["speed_fast"]))
        # 阿克曼车速自适应增益调度：仅在高速直道段 (STAGE_2 / STAGE_4) 且 >2.8m/s 时按 2.8/v 柔和衰减转向灵敏度，
        # 红绿灯逼近 (STAGE_3) 与低速入库 (STAGE_5) 保持 100% 满血 kp/kd！
        v_gain = (2.8 / base_speed) if (base_speed > 2.8 and s in ("STAGE_2_ZEBRA", "STAGE_4_CONES")) else 1.0
        base_steer = raw_lane_steer * v_gain
        esc_floor_v = float(self.ctrl["speed_escape"]) if now < self._escape_until_t else 0.0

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
                stop_y = int(self.vis_cfg["zebra_stop_y"])
                far_margin = int(self.vis_cfg.get("zebra_far_margin_px", 80))
                v_z_far = float(self.ctrl.get("speed_zebra_far", base_speed))
                if z_res["detected"] and z_res["bottom_y"] >= (stop_y - far_margin):
                    # 分段前瞻减速：按距停距线相对像素距触发（兼顾 75°/120° 镜头，避免远景 4m 过早拖速！）
                    out["speed"] = float(self.ctrl["speed_slow"]) if z_res["bottom_y"] >= (stop_y - 40) else min(base_speed, v_z_far)
                elif z_res.get("stripe_count", 0) >= self.zebra.min_stripes and z_res.get("bottom_y", 0) >= (stop_y - far_margin):
                    # 首帧见斑马线即时预减速（确认刹停仍严守 3 帧防抖，消除 3.75m/s 下 2 帧防抖窗口 0.4m 滑行抖动！）
                    out["speed"] = min(base_speed, v_z_far)
                else:
                    out["speed"] = base_speed
                out["steer"] = self._smooth_steer(base_steer, dt=dt_eff)
                return out

            elapsed = now - (self.zebra_stop_start_t or now)
            out["speed"] = 0.0
            out["steer"] = 0.0
            self.last_steer_cmd = 0.0
            if sim_events.get("zebra_done") or elapsed >= float(self.vis_cfg["zebra_stop_sec"]):
                self.zebra_done = True
                self.zebra_stopping = False
                self.zebra_exit_until_t = now + 1.15
                self.zebra_exit_yaw_deg = float(yaw_deg) if yaw_deg is not None else None
                self._advance_stage()
                out["gimbal_pose"] = "TRAFFIC_UP"
                out["event_log"] = f"斑马线停满 {elapsed:.1f}s -> 置 zebra_done=True，进入 STAGE_3_TRAFFIC(云台抬头)"
            return out

        # 阶段 3：光电触发式红绿灯全闭环（联动云台抬头 + 防强光假卡死恢复通道）
        if s == "STAGE_3_TRAFFIC":
            # 斑马线起步越线保护（前 0.85s 车轮正压在斑马线上且云台正从 0° 抬升扫过红跑道，
            # 同步锁定 IMU 航向并屏蔽抬头扫地期红绿灯误检，彻底杜绝阴天/暗光原地误判红灯卡死！）
            if now < self.zebra_exit_until_t and not sim_events.get("green_light") and not sim_events.get("red_light"):
                v_tl_far = float(self.ctrl.get("speed_traffic_approach", 1.65))
                if yaw_deg is not None and self.zebra_exit_yaw_deg is not None:
                    z_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.zebra_exit_yaw_deg)
                    z_steer = max(-6.0, min(6.0, -0.60 * z_yaw_err))
                else:
                    z_steer = 0.0
                out["speed"] = max(esc_floor_v, v_tl_far)
                out["steer"] = self._smooth_steer(z_steer, dt=dt_eff)
                return out

            tl_frame = gimbal_frame if gimbal_frame is not None else front_frame
            tl_res = self.traffic.update(tl_frame, now_t=now)
            if sim_events.get("green_light") or tl_res["go"]:
                self.traffic_done = True
                self._advance_stage()
                out["gimbal_pose"] = "DRIVE"
                out["speed"] = base_speed
                out["steer"] = self._smooth_steer(base_steer, dt=dt_eff)
                reason = tl_res.get("reason") or "GREEN_CONFIRMED"
                out["event_log"] = f"绿灯放行确认({reason}) -> 云台回正，进入 STAGE_4_CONES"
                return out

            if sim_events.get("red_light") or tl_res["phase"] == "RED_CONFIRMED":
                out["speed"] = 0.0
                out["steer"] = 0.0
                self.last_steer_cmd = 0.0
            else:
                # 三段式实车红绿灯逼近控制（不拖慢远距空直道 + 近距灯间距前瞻减速 + 首帧红灯即时预制动！）
                v_tl_far = float(self.ctrl.get("speed_traffic_approach", 1.65))
                v_tl_near = float(self.ctrl.get("speed_traffic_near", 1.00))
                v_tl_prebrake = float(self.ctrl.get("speed_traffic_prebrake", 0.35))
                slow_span = float(self.vis_cfg.get("tl_slowdown_span_px", 105.0))
                lamp_span = float(tl_res.get("lamp_span_px", 0.0))

                if lamp_span >= slow_span:
                    self.tl_seen_near = True
                    self.tl_lost_after_near_frames = 0
                elif self.tl_seen_near and lamp_span <= 0.0:
                    self.tl_lost_after_near_frames += 1
                    if self.tl_lost_after_near_frames == 45:
                        out["event_log"] = "告警：近距见过红绿灯箱后连续 45 帧丢失且未亮红灯（请核实光电触发）"

                if tl_res.get("red_streak", 0) >= 1:
                    # 确认红灯锁状态仍严守 3 帧防抖，但首帧见红立即预制动至 0.35m/s 把滑行距砍半；误报则次帧自动恢复！
                    out["speed"] = max(esc_floor_v, min(v_tl_near, v_tl_prebrake))
                else:
                    if lamp_span >= slow_span:
                        # 按刚性物理三灯圆心距平滑降速至近距安全档，确保压过光电传感器后 0.5m 内稳停不越线
                        ratio_span = min(1.0, (lamp_span - slow_span) / max(30.0, slow_span * 0.55))
                        v_cap = v_tl_far - ratio_span * max(0.0, v_tl_far - v_tl_near)
                    else:
                        v_cap = v_tl_far
                    out["speed"] = max(esc_floor_v, self._dynamic_speed(base_steer, lane_res["warn_edge"], max_v=v_cap))
                # 阶段 3 直道逼近红绿灯时即开始稳定追踪跑道真实基准航向（避开绕锥桶后的大偏航污染！）
                if yaw_deg is not None and lane_res.get("mode") == "BOTH" and abs(base_steer) < 3.5 and abs(lane_res.get("error", 99.0)) < 18.0:
                    if self.track_heading_yaw_deg is None:
                        self.track_heading_yaw_deg = float(yaw_deg)
                    else:
                        dyaw = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                        self.track_heading_yaw_deg = self._wrap_angle_deg(self.track_heading_yaw_deg + 0.15 * dyaw)
                # 斑马线起步越线保护（前 0.85s 车轮正压在 5 条白斑马线上，屏蔽白线循迹以防树影/白条纹猛打方向偏出跑道！）
                if now < self.zebra_exit_until_t:
                    if yaw_deg is not None and self.zebra_exit_yaw_deg is not None:
                        z_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.zebra_exit_yaw_deg)
                        z_steer = max(-6.0, min(6.0, -0.60 * z_yaw_err))
                    else:
                        z_steer = 0.0
                    out["steer"] = self._smooth_steer(z_steer, dt=dt_eff)
                else:
                    out["steer"] = self._smooth_steer(base_steer, dt=dt_eff)
            return out

        # 阶段 4：8cm 反色双锥桶最近锁定 + 单桶锁向 + 距离渐进平滑绕障 + NPU/HSV 双保险 + 紧邻双桶抢断回正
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

            # 6 TOPS NPU 双保险查询（未部署模型或单帧 >80ms 超时时自动无感回退纯 HSV，零阻塞！）
            npu_cone_boxes = None
            if self.npu_detector.available:
                ai_ok, infer_ms, c_boxes, _ = self.npu_detector.infer(front_frame)
                _, selected_boxes, _ = self.dual_ai.select_output(ai_ok, infer_ms, c_boxes, None)
                if selected_boxes:
                    npu_cone_boxes = selected_boxes

            nearest_cone = self.cones.detect_nearest(
                front_frame,
                left_line_x=lane_res["left_x"],
                right_line_x=lane_res["right_x"],
                row_edges=lane_res.get("row_edges"),
                npu_cone_boxes=npu_cone_boxes,
            )
            # 检测是否刚刚越过近处第 1 桶（连续 >=2 帧消失/大幅后退防抖，避免单帧反光误判过桶回正撞桶！）
            cone_start_y = int(self.vis_cfg.get("cone_avoid_start_y", 252))
            cone_full_y = int(self.vis_cfg.get("cone_avoid_full_y", 284))
            cone_passed_y = int(self.vis_cfg.get("cone_passed_min_y", 325))

            if now < self.cone_recover_until_t:
                # 紧邻双桶保护：回正窗口内持续运行锥桶检测，一旦前方出现近距第 2 桶立刻中断回正切入避障！
                if nearest_cone is not None and nearest_cone["bottom_y"] >= cone_start_y:
                    self.cone_recover_until_t = 0.0
                else:
                    rec_steer = base_steer
                    if yaw_deg is not None and self.track_heading_yaw_deg is not None:
                        rec_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                        rec_steer = max(-22.0, min(22.0, base_steer - 0.25 * rec_yaw_err))
                    out["speed"] = max(esc_floor_v, min(base_speed, v_avoid))
                    out["steer"] = self._smooth_steer(rec_steer, dt=dt_eff)
                    return out
            passed_now = False
            if self.cone_in_avoid and self.last_cone_bottom_y >= cone_passed_y:
                if nearest_cone is None or (nearest_cone["bottom_y"] < self.last_cone_bottom_y - 55):
                    self.cone_pass_miss_streak += 1
                    if self.cone_pass_miss_streak >= 2:
                        passed_now = True
                else:
                    self.cone_pass_miss_streak = 0
            else:
                self.cone_pass_miss_streak = 0

            if passed_now:
                self.cone_in_avoid = False
                self.cone_avoid_side = None
                self.last_cone_cx = None
                self.last_cone_bottom_y = 0
                self.cone_pass_miss_streak = 0
                self.cones_passed += 1
                self.cone_recover_until_t = now + float(self.vis_cfg["cone_recover_sec"])
                out["event_log"] = f"绕过第 {self.cones_passed}/2 个锥桶，进入平滑回正窗口"
                if self.cones_passed >= 2:
                    self.cones_done = True
                    self._advance_stage()
                    out["event_log"] = "已绕过 2/2 个锥桶 -> 解锁进入 STAGE_5_PARKING"
                out["speed"] = max(esc_floor_v, min(base_speed, v_avoid))
                out["steer"] = self._smooth_steer(base_steer, dt=dt_eff)
                return out

            # 单帧偶发漏检保护：miss_streak==1 且正在近距绕桶时保持上一帧绕向舵角 1 帧，不猛回中线
            if self.cone_in_avoid and self.cone_pass_miss_streak == 1:
                out["speed"] = max(esc_floor_v, v_avoid)
                out["steer"] = self._smooth_steer(self.last_steer_cmd, dt=dt_eff)
                return out

            # 距离渐进式平滑引入绕障（起止行号全来自 JSON 标定 + 相对车道中心锁向 + 透视边距缩放）
            if nearest_cone is not None and nearest_cone["bottom_y"] >= cone_start_y:
                self.cone_park_peek_streak = 0
                lane_cx = float(lane_res["center"])
                if self.last_cone_cx is not None and abs(float(nearest_cone["cx"]) - self.last_cone_cx) > 75.0:
                    self.cone_avoid_side = None
                if (not self.cone_in_avoid) or (self.cone_avoid_side is None) or (nearest_cone["bottom_y"] < cone_full_y):
                    if abs(float(nearest_cone["cx"]) - lane_cx) >= 8.0 or nearest_cone["bottom_y"] >= (cone_start_y + 12):
                        self.cone_avoid_side = self.cones.choose_avoid_side(
                            nearest_cone, lane_center_x=lane_cx, row_edges=lane_res.get("row_edges")
                        )
                self.cone_in_avoid = True
                self.last_cone_cx = float(nearest_cone["cx"])
                self.last_cone_bottom_y = max(self.last_cone_bottom_y, int(nearest_cone["bottom_y"]))
                target_x = self.cones.compute_avoid_target_x(
                    nearest_cone,
                    left_line_x=lane_res["left_x"],
                    right_line_x=lane_res["right_x"],
                    locked_side=self.cone_avoid_side,
                    lane_center_x=lane_cx,
                    row_edges=lane_res.get("row_edges"),
                )
                avoid_err = target_x - (int(self.cfg["camera"]["width"]) // 2)
                avoid_kp = max(0.22, float(self.ctrl["kp"]) * 1.25)
                raw_avoid_steer = avoid_kp * avoid_err
                # 绕桶叠加 Stanley IMU 航向阻尼：抑制高速绕桶累积过大偏航角冲出 ±0.61m 白线！
                if yaw_deg is not None and self.track_heading_yaw_deg is not None:
                    cone_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                    raw_avoid_steer = max(-22.0, min(22.0, raw_avoid_steer - 0.16 * cone_yaw_err))
                span_y = max(12.0, float(cone_full_y - cone_start_y))
                t_blend = max(0.0, min(1.0, (float(nearest_cone["bottom_y"]) - float(cone_start_y)) / span_y))
                alpha = t_blend * t_blend * (3.0 - 2.0 * t_blend)  # S 型平滑权重
                blended_steer = (1.0 - alpha) * base_steer + alpha * raw_avoid_steer
                out["speed"] = max(esc_floor_v, min(base_speed, v_avoid))
                out["steer"] = self._smooth_steer(blended_steer, dt=dt_eff)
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

            # 直道未绕桶时同步追踪跑道真实基准航向，避免过第2桶后立刻入4号区导致基准航向来不及采样
            if (not self.cone_in_avoid) and yaw_deg is not None and lane_res.get("mode") == "BOTH" and abs(base_steer) < 5.0:
                if self.track_heading_yaw_deg is None:
                    self.track_heading_yaw_deg = float(yaw_deg)
                else:
                    dyaw = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                    self.track_heading_yaw_deg = self._wrap_angle_deg(self.track_heading_yaw_deg + 0.20 * dyaw)

            # 阶段 4 直线逼近段叠加轻度 Stanley IMU 航向阻尼，抑制高速绿灯起步后的横向摇摆；
            # 一旦在远场 ROI 提前发现锥桶（尚未到侧向锁向行 cone_start_y），先提前降至 v_avoid 预减速，
            # 既给 2.65/3.75m/s 留足绕桶侧向抓地力，又避免在远景地平线噪声区过早锁错绕行方向！
            s4_steer = base_steer
            if yaw_deg is not None and self.track_heading_yaw_deg is not None:
                s4_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                s4_steer = max(-22.0, min(22.0, base_steer - 0.10 * s4_yaw_err))
            s4_spd = (
                min(base_speed, v_avoid)
                if (nearest_cone is not None and nearest_cone["bottom_y"] >= (cone_start_y - 6))
                else base_speed
            )
            out["speed"] = max(esc_floor_v, s4_spd)
            out["steer"] = self._smooth_steer(s4_steer, dt=dt_eff)
            return out

        # 阶段 5：4 号区黄胶带入口 + 左右半格蓝面积判空位 + NPU/HSV 双保险 + 编码器定距入库
        if s == "STAGE_5_PARKING":
            v_park = float(self.ctrl.get("speed_parking", 1.10))
            if not self.parking_depth_started:
                npu_board_boxes = None
                if self.npu_detector.available:
                    ai_ok, infer_ms, _, b_boxes = self.npu_detector.infer(front_frame)
                    _, selected_boxes, _ = self.dual_ai.select_output(ai_ok, infer_ms, b_boxes, None)
                    if selected_boxes:
                        npu_board_boxes = selected_boxes
                p_res = self.parking.update(
                    front_frame,
                    row_edges=lane_res.get("row_edges"),
                    npu_board_boxes=npu_board_boxes,
                )
                if sim_events.get("parking_entry"):
                    self.parking_depth_started = True
                    self.parking_depth_start_t = now
                    self.parking_target_slot = sim_events.get("slot") or p_res["slot"] or "RIGHT"
                    out["reset_encoder"] = True
                    out["speed"] = max(esc_floor_v, v_park)
                    out["steer"] = self._smooth_steer(10.0 if self.parking_target_slot == "RIGHT" else -10.0, dt=dt_eff)
                    out["event_log"] = f"识别4号区入口 -> 选空位[{self.parking_target_slot}]，清零编码器开始定距入库"
                    out["need_snapshot"] = True
                    return out

                if p_res["entry_found"]:
                    self.parking_target_slot = p_res["slot"] or "RIGHT"
                    offset_px = 0.48 * self.lane.half_width * (1.0 if self.parking_target_slot == "RIGHT" else -1.0)
                    slot_target_x = lane_res["center"] + offset_px
                    slot_err = slot_target_x - (int(self.cfg["camera"]["width"]) // 2)
                    park_kp = max(0.17, float(self.ctrl["kp"]))
                    vis_slot_steer = max(-14.5, min(14.5, park_kp * slot_err))
                    # 临界阻尼航向控制：防止入库前切半格急打 18° 导致过黄线时大角度甩尾冲过 ±0.585m 白线！
                    if yaw_deg is not None and self.track_heading_yaw_deg is not None:
                        app_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                        slot_steer = max(-14.5, min(14.5, vis_slot_steer - 0.42 * app_yaw_err))
                    else:
                        slot_steer = vis_slot_steer
                    if p_res["entry_crossed"]:
                        self.parking_depth_started = True
                        self.parking_depth_start_t = now
                        if self.track_heading_yaw_deg is not None:
                            # 优先锁定直道逼近阶段测得的真实跑道方向，避免把切半格时的斜向偏航角当成“直行基准”！
                            self.parking_lock_yaw_deg = float(self.track_heading_yaw_deg)
                        elif yaw_deg is not None:
                            self.parking_lock_yaw_deg = float(yaw_deg)
                        out["reset_encoder"] = True
                        out["event_log"] = f"入口黄线过底边 -> 锁定空位[{self.parking_target_slot}]，清零编码器开始定距入库"
                        out["need_snapshot"] = True
                    out["speed"] = max(esc_floor_v, v_park)
                    out["steer"] = self._smooth_steer(slot_steer, dt=dt_eff)
                    return out

                # 尚未看到 4 号区入口黄线前：仅在车身真正跑直 (|steer|<3.5° 且 |err|<18px) 时更新跑道基准航向，
                # 杜绝刚绕完第 2 桶以 +16° 斜角回中线时污染 track_heading_yaw_deg！
                if yaw_deg is not None and lane_res.get("mode") == "BOTH" and abs(base_steer) < 3.5 and abs(lane_res.get("error", 99.0)) < 18.0:
                    if self.track_heading_yaw_deg is None:
                        self.track_heading_yaw_deg = float(yaw_deg)
                    else:
                        dyaw = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                        self.track_heading_yaw_deg = self._wrap_angle_deg(self.track_heading_yaw_deg + 0.15 * dyaw)
                # 刚绕完第 2 桶进入 4 号区前瞻段：叠加 Stanley IMU 航向阻尼并限速平滑回中，
                # 低速停车段按速度调度保底增益 park_kp>=0.17，避免冲刺档低 kp 在慢速入库时回中偏软！
                park_kp = max(0.17, float(self.ctrl["kp"]))
                kp_scale = park_kp / max(0.05, float(self.ctrl["kp"]))
                approach_steer = max(-22.0, min(22.0, base_steer * kp_scale))
                app_yaw_err = 0.0
                if yaw_deg is not None and self.track_heading_yaw_deg is not None:
                    app_yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.track_heading_yaw_deg)
                    approach_steer = max(-20.0, min(20.0, approach_steer - 0.38 * app_yaw_err))
                # 刚出第 2 桶进入 4 号区前瞻段限速平滑回中（支持 JSON 显式标定 speed_parking_approach，大偏航角强制限速防甩尾压线！）
                v_park_app = self.ctrl.get("speed_parking_approach")
                if v_park_app is not None:
                    v_park_pre = min(base_speed, float(v_park_app))
                    if abs(app_yaw_err) > 10.0:
                        v_park_pre = min(v_park_pre, max(esc_floor_v, v_park * 0.85))
                else:
                    v_park_pre = min(base_speed, max(v_park * 1.25, 1.65)) if abs(app_yaw_err) > 7.0 else base_speed
                out["speed"] = max(esc_floor_v, v_park_pre)
                out["steer"] = self._smooth_steer(approach_steer, dt=dt_eff)
                return out

            v_park_final = float(self.ctrl.get("speed_parking_final", self.ctrl["speed_slow"]))
            depth_elapsed = (now - self.parking_depth_start_t) if self.parking_depth_start_t is not None else 0.0
            max_depth_sec = (float(self.parking.target_cm) / max(20.0, v_park_final * 100.0)) * 1.65 + 0.50
            depth_timeout = (self.parking_depth_start_t is not None) and (depth_elapsed >= max_depth_sec)

            if sim_events.get("parked_in_free_slot") or self.parking.reached_target_depth(trip_distance_cm) or depth_timeout:
                self.parking_done = True
                self.parking_depth_timeout_fallback = bool(depth_timeout and not self.parking.reached_target_depth(trip_distance_cm))
                self._advance_stage()
                out["speed"] = 0.0
                out["steer"] = 0.0
                self.last_steer_cmd = 0.0
                out["enter_finish_qr"] = True
                out["qr_slot"] = self.parking_target_slot
                if self.parking_depth_timeout_fallback:
                    out["event_log"] = (
                        f"编码器定距物理超时兜底({depth_elapsed:.2f}s >= {max_depth_sec:.2f}s, enc={trip_distance_cm:.1f}cm) "
                        f"-> 防撞底板强制刹停进入 STAGE_6_FINISH 车位[{self.parking_target_slot}]！"
                    )
                else:
                    out["event_log"] = f"编码器定距入库完成({trip_distance_cm:.1f}cm) -> 进入 STAGE_6_FINISH 车位[{self.parking_target_slot}]高清扫码！"
                out["need_snapshot"] = True
                return out

            # 定距入库期间：视觉半格中线引导 + 200Hz IMU 跑道基准航向角闭环稳向融合
            # （单边白线被蓝板/黄带遮挡时提高 IMU 回正权重，双边全丢时 100% 交由 IMU 锁直！）
            offset_px = 0.54 * self.lane.half_width * (1.0 if self.parking_target_slot == "RIGHT" else -1.0)
            slot_target_x = lane_res["center"] + offset_px
            slot_err = slot_target_x - (int(self.cfg["camera"]["width"]) // 2)
            park_kp = max(0.17, float(self.ctrl["kp"]))
            vis_steer = max(-18.0, min(18.0, park_kp * slot_err))
            if yaw_deg is not None and self.parking_lock_yaw_deg is not None:
                yaw_err = self._wrap_angle_deg(float(yaw_deg) - self.parking_lock_yaw_deg)
                imu_steer = max(-17.0, min(17.0, -1.10 * yaw_err))
                l_mode = lane_res.get("mode", "")
                lane_occluded = (l_mode == "LOST_BOTH") or (lane_res.get("left_x") is None and lane_res.get("right_x") is None)
                if lane_occluded:
                    fused_steer = imu_steer
                elif l_mode != "BOTH":
                    fused_steer = 0.25 * vis_steer + 0.75 * imu_steer
                else:
                    fused_steer = 0.50 * vis_steer + 0.50 * imu_steer
            else:
                fused_steer = vis_steer
            out["speed"] = max(esc_floor_v, float(self.ctrl.get("speed_parking_final", self.ctrl["speed_slow"])))
            out["steer"] = self._smooth_steer(max(-18.0, min(18.0, fused_steer)), dt=dt_eff)
            return out

        # 阶段 6：FINISH 锁死底盘电机 0 + 按左右车位对准二维码 + 轻量回字框闭环居中 + 过曝自降曝
        out["speed"] = 0.0
        out["steer"] = 0.0
        out["qr_slot"] = self.parking_target_slot
        if not self.finish_actions_done:
            self.finish_actions_done = True
            out["enter_finish_qr"] = True
            return out

        if gimbal_frame is not None:
            qr_res = self.qr_align.update(gimbal_frame, now_t=now)
            if abs(qr_res["delta_yaw_deg"]) > 0.05 or abs(qr_res["delta_pitch_deg"]) > 0.05:
                out["gimbal_delta"] = (qr_res["delta_yaw_deg"], qr_res["delta_pitch_deg"])
            if qr_res["step_down_exposure"]:
                out["qr_exposure_step"] = True
        return out
