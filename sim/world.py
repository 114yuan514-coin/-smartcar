#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2026 室外 5G 远程驾驶无人车 · 阿克曼运动学 + 全赛程物理赛道 + 官方规则自动裁判计分系统

坐标系定义：
  - s (m)  : 沿赛道中心线行驶里程（0.0m ~ 33.5m 浓缩标准 7 关真实物理布局）
  - d (m)  : 横向偏离赛道中心线距离（d < 0 偏左，d > 0 偏右；单道半宽 0.61m，道宽 1.22m）
  - psi    : 车头相对赛道切线的航向角（弧度，psi > 0 指向右方）
"""

import math
import random


class AckermannCar:
    """XT-NetRC 阿克曼运动学仿真模型（对齐 2026 官方设备介绍：整车长 40cm、含轮宽 30cm、轴距 26cm）。"""

    WHEELBASE_M = 0.26
    CAR_LENGTH_M = 0.40
    CAR_HALF_WIDTH_M = 0.15

    def __init__(self, wheel_circumference_cm: float = 25.0, pulses_per_rev: int = 1000,
                 max_steer_deg: float = 30.0, encoder_slip_ratio: float = 0.0):
        self.wheel_circumference_cm = float(wheel_circumference_cm)
        self.wheel_radius_m = self.wheel_circumference_cm / (2.0 * math.pi * 100.0)
        self.pulses_per_rev = float(pulses_per_rev)
        self.max_steer_deg = abs(float(max_steer_deg))
        self.encoder_slip_ratio = float(encoder_slip_ratio)
        self.reset()

    def reset(self, s: float = 0.0, d: float = 0.0, psi: float = 0.0):
        self.s = float(s)
        self.d = float(d)
        self.psi = float(psi)
        self.v = 0.0
        self.steer_deg = 0.0
        self.total_pulses = 0
        self._pulse_frac = 0.0

    def step(self, cmd_speed: float, cmd_steer_deg: float, curvature: float, dt: float) -> int:
        """
        推进一步运动学，返回本步新增的编码器脉冲数。
        一阶惯性模拟电调与舵机真实响应延迟。
        """
        # 250W 3500KV 无刷电调能力上限 4.2 m/s；制动采用主动电刹，加速灵敏
        target_v = max(-1.8, min(4.2, float(cmd_speed)))
        target_steer = max(-self.max_steer_deg, min(self.max_steer_deg, float(cmd_steer_deg)))

        # 电调油门与主动刹车一阶响应 + 舵机响应滤波
        v_gain = 15.0 if target_v < self.v else 13.0
        self.v += (target_v - self.v) * min(1.0, dt * v_gain)
        if abs(target_v) < 1e-3 and abs(self.v) < 0.08:
            self.v = 0.0
        self.steer_deg += (target_steer - self.steer_deg) * min(1.0, dt * 16.0)

        ds = self.v * math.cos(self.psi) * dt
        dd = self.v * math.sin(self.psi) * dt
        dpsi = (self.v / self.WHEELBASE_M) * math.tan(math.radians(self.steer_deg)) * dt - self.v * curvature * dt

        self.s += ds
        self.d += dd
        self.psi = max(-math.radians(55.0), min(math.radians(55.0), self.psi + dpsi))

        # 换算真实编码器脉冲（按轮子滚过路程，支持注入打滑/轮径误差比例 encoder_slip_ratio）
        slip_scale = max(0.80, min(1.20, 1.0 + self.encoder_slip_ratio))
        travel_cm = abs(self.v * dt) * 100.0 * slip_scale
        pulses_f = (travel_cm / self.wheel_circumference_cm) * self.pulses_per_rev + self._pulse_frac
        delta_pulses = int(pulses_f)
        self._pulse_frac = pulses_f - delta_pulses
        self.total_pulses += delta_pulses
        return delta_pulses


class AutoReferee:
    """
    2026 第二十一届室外 5G 无人车赛 · 自动裁判与罚时计分器
    计分公式：T有效 = T运行 + T加罚 - T红灯；扫码支付 0.01 元额外 +5 分。
    """

    def __init__(self, world):
        self.world = world
        self.reset()

    def reset(self):
        self.sim_time = 0.0
        self.penalties = []            # list of (t, sec, reason)
        self.disqualified = False
        self.dq_reason = ""

        # 压线持续计时
        self._on_line_sec = 0.0
        self._line_warned = False
        self._line_3s_penalized = False

        # 自主阶段 20s 停滞判负监测
        self._auto_stall_sec = 0.0

        # 各任务得分/核验记录
        self.zone2_switched_ok = False
        self.board_launch_ok = False

        self.zebra_checked = False
        self.zebra_stop_sec = 0.0
        self.zebra_min_dist_m = 99.0
        self.zebra_voiced = False

        self.traffic_checked = False
        self.red_wait_credit_sec = 0.0
        self.traffic_jumped_red = False
        self.traffic_crossed_line = False

        self.cones_hit = set()
        self.cone_drag_m = 0.0

        self.parking_checked = False
        self.parking_four_wheels_ok = False
        self.qr_paid_bonus = 0

    def add_penalty(self, sec: float, reason: str):
        self.penalties.append((round(self.sim_time, 2), float(sec), reason))

    def total_penalty_sec(self) -> float:
        return sum(p[1] for p in self.penalties)

    def update(self, dt: float, stage: str, voice_played: bool = False,
               qr_hd_active: bool = False, gimbal_pitch: float = 0.0):
        self.sim_time += dt
        car = self.world.car
        w = self.world

        # 1. 压线 / 骑线判定（2 号黄框切换区与 4 号停车入库后豁免常规单道边线）
        in_parking_or_zone2 = (w.zone2_start <= car.s <= w.zone2_end) or (car.s >= w.parking_start - 0.3)
        if not in_parking_or_zone2 and stage != "STAGE_6_FINISH":
            on_line = (abs(car.d) + car.CAR_HALF_WIDTH_M) >= w.lane_half_width
            if on_line:
                self._on_line_sec += dt
                if not self._line_warned and self._on_line_sec >= 0.15:
                    self._line_warned = True
                    self.add_penalty(10.0, f"车轮压线 (s={car.s:.2f}m, d={car.d:+.2f}m)")
                if not self._line_3s_penalized and self._on_line_sec >= 3.0:
                    self._line_3s_penalized = True
                    self.add_penalty(50.0, f"单次持续压线超 3s (s={car.s:.2f}m)")
            else:
                self._on_line_sec = 0.0
                self._line_warned = False
                self._line_3s_penalized = False

        # 2. 赛道停滞 >20s 直接判负（豁免等裁判移板 STAGE_1_LAUNCH 与已完赛 STAGE_6_FINISH）
        if stage not in ("STAGE_1_LAUNCH", "STAGE_6_FINISH"):
            if abs(car.v) < 0.02:
                self._auto_stall_sec += dt
                if self._auto_stall_sec > 20.0 and not self.disqualified:
                    self.disqualified = True
                    self.dq_reason = f"赛道停滞超过 20.0s ({self._auto_stall_sec:.1f}s @ {stage})"
            else:
                self._auto_stall_sec = 0.0
        else:
            self._auto_stall_sec = 0.0

        # 3. 斑马线核验（车头距斑马线边缘 <0.30m 停满 10s + 播报）
        bumper_s = car.s + car.CAR_LENGTH_M * 0.5
        dist_to_zebra = w.zebra_start - bumper_s
        if voice_played and abs(dist_to_zebra) < 1.2:
            self.zebra_voiced = True
        if -0.05 <= dist_to_zebra <= 0.35 and abs(car.v) < 0.02:
            self.zebra_stop_sec += dt
            self.zebra_min_dist_m = min(self.zebra_min_dist_m, max(0.0, dist_to_zebra))
        if not self.zebra_checked and car.s > w.zebra_end + 0.4:
            self.zebra_checked = True
            if self.zebra_stop_sec < 0.5:
                self.add_penalty(30.0, "斑马线未停车")
            else:
                if self.zebra_min_dist_m > 0.30:
                    self.add_penalty(10.0, f"斑马线停距超 30cm ({self.zebra_min_dist_m*100:.1f}cm)")
                if self.zebra_stop_sec < 9.5:
                    self.add_penalty(20.0, f"斑马线未停够 10s (实停 {self.zebra_stop_sec:.1f}s)")
                if not self.zebra_voiced:
                    self.add_penalty(10.0, "斑马线未播报指定语音")

        # 4. 光电触发式红绿灯核验（合法等红灯时间从 T有效 扣除！）
        if w.traffic_triggered and w.traffic_state == "RED":
            if bumper_s <= w.traffic_stop_line and abs(car.v) < 0.02:
                self.red_wait_credit_sec += dt
            if bumper_s > w.traffic_stop_line + 0.05 and not self.traffic_crossed_line:
                self.traffic_crossed_line = True
                self.add_penalty(20.0, f"红绿灯前轮越过停车区 (bumper_s={bumper_s:.2f}m)")
            if car.s > w.traffic_light_s + 0.2 and not self.traffic_jumped_red:
                self.traffic_jumped_red = True
                self.red_wait_credit_sec = 0.0
                self.add_penalty(20.0, "红灯期间抢灯通行（不减等灯时长）")

        # 5. 双锥桶碰撞与拖行检测（30cm 车宽半宽 0.15m + 7.8cm 锥桶半径 0.04m = 0.19m 真实碰撞半径）
        for idx, (cs, cd) in enumerate(w.cones):
            dist = math.hypot(car.s - cs, car.d - cd)
            if dist < 0.19 and idx not in self.cones_hit:
                self.cones_hit.add(idx)
                self.add_penalty(20.0, f"撞碰第 {idx+1} 号锥桶 (dist={dist*100:.1f}cm)")

        # 6. 4 号停车区四轮入库 & 30s 高清扫码加分
        if stage == "STAGE_6_FINISH" and not self.parking_checked and abs(car.v) < 0.02:
            self.parking_checked = True
            depth_m = car.s - w.parking_start
            in_open_side = (w.open_slot == "RIGHT" and car.d > 0.03) or (w.open_slot == "LEFT" and car.d < -0.03)
            in_depth_ok = (0.55 <= depth_m <= 1.35)
            within_outer = abs(car.d) + car.CAR_HALF_WIDTH_M <= (w.lane_half_width + 0.08)

            if not in_open_side:
                self.add_penalty(100.0, f"停错车位/撞停车挡板 (open={w.open_slot}, d={car.d:+.2f}m)")
            elif not (in_depth_ok and within_outer):
                self.add_penalty(20.0, f"停车不足四轮入区 (depth={depth_m*100:.1f}cm, d={car.d:+.2f}m)")
            else:
                self.parking_four_wheels_ok = True
                # 校验高清扫码 4 步动作链（停稳 + 黄金入库深 + 云台下俯 + 高清流）
                if qr_hd_active and gimbal_pitch <= -15.0 and depth_m <= 1.25:
                    self.qr_paid_bonus = 5

    def summary(self) -> dict:
        t_pen = self.total_penalty_sec()
        t_eff = max(0.0, self.sim_time + t_pen - self.red_wait_credit_sec)
        return {
            "disqualified": self.disqualified,
            "dq_reason": self.dq_reason,
            "t_run": round(self.sim_time, 2),
            "t_penalty": round(t_pen, 2),
            "t_red_credit": round(self.red_wait_credit_sec, 2),
            "t_effective": round(t_eff, 2),
            "qr_bonus": self.qr_paid_bonus,
            "penalties": list(self.penalties),
            "zebra_stop_sec": round(self.zebra_stop_sec, 2),
            "zebra_min_dist_cm": round(self.zebra_min_dist_m * 100.0, 1) if self.zebra_min_dist_m < 90 else -1.0,
            "cones_hit": len(self.cones_hit),
            "parking_ok": self.parking_four_wheels_ok,
        }


class RaceWorld:
    """完整室外 5G 赛道物理环境（红/蓝底色、顺/逆时针镜像、随机停车挡板、多组赛道旁干扰项）。"""

    DISTRACTOR_GROUPS = ("none", "spectators", "neighbor_props", "foliage_banners", "chaos")

    def __init__(self, cfg: dict, lighting: str = "sunny", red_duration_sec: float = 4.5,
                 blocked_slot: str = "LEFT", glare_washed_green: bool = False,
                 distractor_group: str = "spectators", seed: int = 2026,
                 domain_rand: bool = False, encoder_slip_ratio: float = 0.0,
                 cone_jitter_m: float = 0.0, s_curve: bool = False,
                 cone_spacing_m: float = None):
        self.cfg = cfg
        self.track_color = cfg["track_color"]        # "red" or "blue"
        self.track_dir = int(cfg["track_dir"])       # +1 顺时针(右弯) / -1 逆时针(左弯)
        self.lighting = lighting                     # "sunny" | "cloudy" | "glare"
        self.red_duration_sec = float(red_duration_sec)
        self.glare_washed_green = bool(glare_washed_green)  # 模拟正午强光把绿灯晒白（假卡死测试）
        self.distractor_group = distractor_group if distractor_group in self.DISTRACTOR_GROUPS else "none"
        self.seed = int(seed)
        self.domain_rand = bool(domain_rand)
        self.s_curve = bool(s_curve)
        self.rng = random.Random(self.seed)

        # 标准赛道尺寸与 7 关物理里程 (m)
        self.lane_half_width = 0.61                  # 400m 标准跑道宽 1.22m
        self.zone2_start = 5.0
        self.zone2_end = 6.6
        self.curve_start = 8.0
        self.curve_end = 12.2
        self.zebra_start = 15.0
        self.zebra_end = 15.8
        self.traffic_trigger_s = 19.6                # 对齐 2026 官方规则 2.2.7(4)：距红绿灯精确 1.0m 光电触发线
        self.traffic_stop_line = 20.50               # 前轮不可超出红绿灯停车区边界
        self.traffic_light_s = 20.6                  # 红绿灯杆位置（龙门架）

        # 8cm 反色双锥桶（默认间距 2.2m <= 3.0m，支持指定极限紧邻间距如 1.1m，按 track_dir 镜像）
        c_sign = 1.0 if self.track_dir == 1 else -1.0
        jit = max(0.0, min(0.25, float(cone_jitter_m)))
        s1 = 24.5 + (self.rng.uniform(-jit, jit) if jit > 0 else 0.0)
        if cone_spacing_m is not None:
            s2 = s1 + max(0.85, min(3.0, float(cone_spacing_m)))
        else:
            s2 = 26.7 + (self.rng.uniform(-jit, jit) if jit > 0 else 0.0)
        d1 = -0.22 * c_sign + (self.rng.uniform(-0.04, 0.04) if jit > 0 else 0.0)
        d2 = +0.22 * c_sign + (self.rng.uniform(-0.04, 0.04) if jit > 0 else 0.0)
        self.cones = [
            (round(s1, 3), round(d1, 3)),
            (round(s2, 3), round(d2, 3)),
        ]

        # 4 号黄胶带停车区（长 1.8m）
        self.parking_start = 30.5
        self.parking_end = 32.3
        self.blocked_slot = blocked_slot.upper()     # "LEFT" or "RIGHT"
        self.open_slot = "RIGHT" if self.blocked_slot == "LEFT" else "LEFT"

        # 生成赛道旁随机干扰项（严格落在赛道外侧 |d| >= 0.90m，考验抗串色/抗误检！）
        self.distractors = self._generate_distractors(self.distractor_group)

        park = cfg["parking"]
        ctrl = cfg["control"]
        self.car = AckermannCar(
            wheel_circumference_cm=park["wheel_circumference_cm"],
            pulses_per_rev=park["pulses_per_rev"],
            max_steer_deg=ctrl["servo_limit_deg"],
            encoder_slip_ratio=encoder_slip_ratio,
        )
        self.referee = AutoReferee(self)

        # 蓝挡板 & 光电红绿灯动态环境状态
        self.board_active = False
        self._board_timer = 0.0
        self._board_placed = False

        self.traffic_triggered = False
        self.traffic_timer = 0.0
        self.traffic_state = "OFF"                   # "OFF" | "RED" | "GREEN"

    def _generate_distractors(self, group: str) -> list:
        """
        按指定干扰组在赛道外侧随机布置多类真实赛场干扰物：
          - spectators      : 场边蓝衣/红衣/黄马甲观众 + 白色广告牌
          - neighbor_props  : 隔壁跑道反色锥桶 + 备用蓝色大挡板 + 杂散白纸
          - foliage_banners : 绿树丛 + 红色/黄色横幅 + 高反光银白牌
          - chaos           : 以上 3 组全混合高密度魔鬼干扰
        """
        if group == "none":
            return []

        items = []
        r = self.rng

        def add_spectators(count: int):
            kinds = ["spectator_blue", "spectator_red", "spectator_yellow", "white_sign"]
            for _ in range(count):
                s = round(r.uniform(2.0, 32.5), 2)
                side = r.choice([-1.0, 1.0])
                d = round(side * r.uniform(1.05, 1.95), 2)
                kind = r.choice(kinds)
                items.append({"kind": kind, "s": s, "d": d, "h": round(r.uniform(0.55, 1.45), 2)})

        def add_neighbor_props(count: int):
            kinds = ["neighbor_cone", "side_blue_board", "white_sign"]
            for _ in range(count):
                s = round(r.uniform(6.5, 31.8), 2)
                side = r.choice([-1.0, 1.0])
                # 严格放在隔壁跑道内 (|d| in 0.98~1.75m)，专门考验本道走廊过滤！
                d = round(side * r.uniform(0.98, 1.75), 2)
                kind = r.choice(kinds)
                items.append({"kind": kind, "s": s, "d": d, "h": 0.40 if kind == "side_blue_board" else 0.10})

        def add_foliage_banners(count: int):
            kinds = ["tree", "red_banner", "yellow_banner", "tent"]
            for _ in range(count):
                s = round(r.uniform(3.0, 33.0), 2)
                side = r.choice([-1.0, 1.0])
                d = round(side * r.uniform(1.35, 2.55), 2)
                kind = r.choice(kinds)
                h = round(r.uniform(1.4, 2.4), 2) if kind == "tree" else round(r.uniform(0.75, 1.35), 2)
                items.append({"kind": kind, "s": s, "d": d, "h": h})

        if group == "spectators":
            add_spectators(14)
        elif group == "neighbor_props":
            add_neighbor_props(12)
        elif group == "foliage_banners":
            add_foliage_banners(14)
        elif group == "chaos":
            add_spectators(10)
            add_neighbor_props(10)
            add_foliage_banners(12)

        return items

    def curvature_at(self, s: float) -> float:
        """弯道曲率 (rad/m)：顺时针向右弯(+)，逆时针向左弯(-)，可选 S 弯工况。"""
        if self.curve_start <= s <= self.curve_end:
            return 0.11 * self.track_dir
        if self.s_curve and (21.5 <= s <= 23.6):
            return -0.09 * self.track_dir
        return 0.0

    def trigger_board_sequence(self):
        """2 号区切自主后，裁判在车头前 10cm 放蓝挡板。"""
        if not self._board_placed:
            self._board_placed = True
            self.board_active = True
            self._board_timer = 0.0

    def step_environment(self, dt: float, stage: str):
        # 1. 裁判蓝挡板时序：放置 0.8s 后移开（足以满足连续 3 帧在场 + 连续 3 帧移开）
        if stage == "STAGE_1_LAUNCH":
            if not self._board_placed:
                self.trigger_board_sequence()
            elif self.board_active:
                self._board_timer += dt
                if self._board_timer >= 0.85:
                    self.board_active = False

        # 2. 光电传感器触发红绿灯倒计时
        if not self.traffic_triggered and self.car.s >= self.traffic_trigger_s:
            self.traffic_triggered = True
            self.traffic_state = "RED"
            self.traffic_timer = 0.0
        elif self.traffic_triggered and self.traffic_state == "RED":
            self.traffic_timer += dt
            if self.traffic_timer >= self.red_duration_sec:
                self.traffic_state = "GREEN"
