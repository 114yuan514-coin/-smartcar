#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smartcar_2026 实时 3D 仿真可视化服务器 · Pro 升级版
支持：
  1. 自动极速全赛程 (<30s) 与 手动 5G 键盘遥控第一阶段 (W/A/S/D + Space 切自主) 实时切换；
  2. 实时故障注入演练：5G 断网两级急停 (0.3s/0.8s)、正午强光晒白绿灯假卡死恢复、红绿灯硬件卡死 16s 脱困；
  3. 实时推流 3D 位姿、3D 轨迹尾迹、云台抬头/扫码视线、真实双摄 OpenCV 画面与 2026 裁判计分板。

用法（在 Ubuntu 虚拟机执行）：
  cd ~/smartcar_2026
  python3 -u sim/web_3d_server.py --port 8088

在 Windows 浏览器打开：
  http://192.168.64.128:8088
"""

import argparse
import json
import math
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2

from drivers.chassis import ChassisDriver
from drivers.gimbal import GimbalDriver
from drivers.sensors import ImuEncoderSensors
from drivers.audio import VoicePlayer
from fsm import RacePipelineFSM, StallWatchdog
from net import UdpRemoteReceiver, AdaptiveVideoStreamer
from utils.hud_overlay import draw_front_ar_hud, draw_gimbal_ar_hud
from sim.world import RaceWorld
from sim.camera_renderer import SyntheticCameraRenderer
from version import VERSION


class Live3DSimEngine:
    """后台实时仿真引擎：驱动真实 vision/ + fsm/ + net/，输出 3D 世界坐标与遥测。"""

    PRESETS = {
        "sunny":         ("configs/config_sunny.json",         "sunny",  "LEFT",  4.5,   False),
        "cloudy":        ("configs/config_cloudy.json",        "cloudy", "RIGHT", 4.5,   False),
        "glare":         ("configs/config_glare.json",         "glare",  "LEFT",  4.5,   False),
        "sprint_sunny":  ("configs/config_sprint_sunny.json",  "sunny",  "LEFT",  4.5,   False),
        "sprint_cloudy": ("configs/config_sprint_cloudy.json", "cloudy", "RIGHT", 4.5,   False),
        "sprint_glare":  ("configs/config_sprint_sunny.json",  "glare",  "LEFT",  4.5,   False),
        "glare_green":   ("configs/config_glare.json",         "glare",  "LEFT",  4.5,   True),
        "tl_stuck":      ("configs/config_sunny.json",         "sunny",  "LEFT",  999.0, False),
    }

    PRESET_TO_COMBO = {
        "sunny":         ("conservative", "red",  "sunny"),
        "cloudy":        ("conservative", "blue", "cloudy"),
        "glare":         ("conservative", "red",  "glare"),
        "sprint_sunny":  ("sprint",       "red",  "sunny"),
        "sprint_cloudy": ("sprint",       "blue", "cloudy"),
        "sprint_glare":  ("sprint",       "red",  "glare"),
        "glare_green":   ("conservative", "red",  "glare_green"),
        "tl_stuck":      ("conservative", "red",  "tl_stuck"),
    }

    def __init__(self, preset: str = "sunny", distractor_group: str = "chaos"):
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self.renderer = SyntheticCameraRenderer()

        self.preset = preset if preset in self.PRESETS else "sunny"
        self.speed_tier, self.track_color_sel, self.env_mode = self.PRESET_TO_COMBO.get(
            self.preset, ("sprint", "red", "sunny")
        )
        self.domain_rand = False
        self.distractor_group = distractor_group if distractor_group in RaceWorld.DISTRACTOR_GROUPS else "chaos"
        self.distractor_seed = 2026
        self.blocked_slot_override = None  # None=跟随预设, "LEFT"=右格为空位, "RIGHT"=左格为空位
        self.paused = False
        self.speed_mult = 1.0
        self.manual_stage0 = False

        # 手动 5G 遥控输入状态
        self.manual_keys = {"w": False, "s": False, "a": False, "d": False}
        self.manual_gear = "fast"  # "fast" | "slow"
        self.disconnect_until_t = -1.0
        self.watchdog_status = "NORMAL"
        self.lock_toast = ""
        self.lock_toast_until = 0.0

        self.wheel_spin_rad = 0.0
        self.front_jpg = b""
        self.gimbal_jpg = b""
        self.events = []
        self.track_centerline = []
        self.trail_pts = []
        self.scan_rings_3d = []
        self.hud_scan_range = (0.25, 4.50)

        self.reset(self.preset)

    def _build_3d_centerline(self, world: RaceWorld, max_s: float = 34.5, step: float = 0.25):
        pts = []
        x, z, heading = 0.0, 0.0, 0.0
        s = 0.0
        while s <= max_s + 1e-6:
            pts.append((round(s, 3), round(x, 4), round(z, 4), round(heading, 5)))
            k = world.curvature_at(s)
            heading += k * step
            x += math.cos(heading) * step
            z += math.sin(heading) * step
            s += step
        return pts

    def _sd_to_xz(self, s: float, d: float):
        pts = self.track_centerline
        if not pts:
            return s, d, 0.0
        s_clamped = max(0.0, min(pts[-1][0], s))
        idx = int(s_clamped / 0.25)
        if idx >= len(pts) - 1:
            _, cx, cz, th = pts[-1]
        else:
            s0, x0, z0, t0 = pts[idx]
            s1, x1, z1, t1 = pts[idx + 1]
            alpha = (s_clamped - s0) / max(1e-6, (s1 - s0))
            cx = x0 + (x1 - x0) * alpha
            cz = z0 + (z1 - z0) * alpha
            th = t0 + (t1 - t0) * alpha
        wx = cx - math.sin(th) * d
        wz = cz + math.cos(th) * d
        return wx, wz, th

    def reset(self, preset: str = None, manual_stage0: bool = None,
              distractor_group: str = None, distractor_seed: int = None,
              blocked_slot: str = None, speed_tier: str = None,
              track_color: str = None, env_mode: str = None,
              domain_rand: bool = None):
        with self._lock:
            if preset and preset in self.PRESETS:
                self.preset = preset
                self.speed_tier, self.track_color_sel, self.env_mode = self.PRESET_TO_COMBO[preset]
            if speed_tier in ("conservative", "sprint"):
                self.speed_tier = speed_tier
            if track_color in ("red", "blue"):
                self.track_color_sel = track_color
            if env_mode in ("sunny", "cloudy", "glare", "glare_green", "tl_stuck"):
                self.env_mode = env_mode
            if domain_rand is not None:
                self.domain_rand = bool(domain_rand)
            if manual_stage0 is not None:
                self.manual_stage0 = bool(manual_stage0)
            if distractor_group and distractor_group in RaceWorld.DISTRACTOR_GROUPS:
                self.distractor_group = distractor_group
            if distractor_seed is not None:
                self.distractor_seed = int(distractor_seed)
            if blocked_slot in ("LEFT", "RIGHT"):
                self.blocked_slot_override = blocked_slot

            # 按正交组合动态选择真实配置 JSON（绝不改核心算法，100% 跑实车同一套代码！）
            if self.speed_tier == "sprint":
                cfg_rel = "configs/config_sprint_cloudy.json" if self.track_color_sel == "blue" else "configs/config_sprint_sunny.json"
            else:
                if self.track_color_sel == "blue":
                    cfg_rel = "configs/config_cloudy.json"
                elif self.env_mode in ("glare", "glare_green"):
                    cfg_rel = "configs/config_glare.json"
                else:
                    cfg_rel = "configs/config_sunny.json"

            lighting_map = {
                "sunny": ("sunny", 4.5, False),
                "cloudy": ("cloudy", 4.5, False),
                "glare": ("glare", 4.5, False),
                "glare_green": ("glare", 4.5, True),
                "tl_stuck": ("sunny", 999.0, False),
            }
            lighting, red_s, washed_green = lighting_map[self.env_mode]
            preset_blk = "RIGHT" if self.track_color_sel == "blue" else "LEFT"
            blk_slot = self.blocked_slot_override if self.blocked_slot_override in ("LEFT", "RIGHT") else preset_blk
            with open(os.path.join(PROJECT_ROOT, cfg_rel), "r", encoding="utf-8") as f:
                self.cfg = json.load(f)

            self.world = RaceWorld(
                self.cfg,
                lighting=lighting,
                red_duration_sec=red_s,
                blocked_slot=blk_slot,
                glare_washed_green=washed_green,
                distractor_group=self.distractor_group,
                seed=self.distractor_seed,
                domain_rand=self.domain_rand,
                cone_jitter_m=0.10 if self.domain_rand else 0.0,
            )
            self.track_centerline = self._build_3d_centerline(self.world)
            self.trail_pts = []

            self.chassis = ChassisDriver(self.cfg, sim_mode=True)
            self.sensors = ImuEncoderSensors(self.cfg, sim_mode=True)
            self.gimbal = GimbalDriver(self.cfg, sim_mode=True)
            self.voice = VoicePlayer(self.cfg, project_root=PROJECT_ROOT, sim_mode=True)
            self.video_streamer = AdaptiveVideoStreamer(self.cfg)
            self.fsm = RacePipelineFSM(self.cfg)
            self.stall_wd = StallWatchdog(
                max_auto_stop_sec=float(self.cfg["control"]["max_stop_watchdog_sec"]),
                remote_warn_sec=float(self.cfg["network"].get("remote_idle_warn_sec", 10.0)),
            )
            self.udp_rx = UdpRemoteReceiver(
                slow_sec=float(self.cfg["network"]["watchdog_slow_sec"]),
                stop_sec=float(self.cfg["network"]["watchdog_stop_sec"]),
            )
            self.sim_t = 0.0
            self.remote_seq = 0
            self.wheel_spin_rad = 0.0
            self.disconnect_until_t = -1.0
            self.watchdog_status = "IDLE"
            self.lock_toast = ""
            self.board_bg_calibrated = False
            self.manual_keys = {"w": False, "s": False, "a": False, "d": False}

            mode_str = "手动5G遥控模式(W/A/S/D+Space)" if self.manual_stage0 else "全自动极速演练模式"
            self.events = [(0.0, "STAGE_0_REMOTE", f"3D 仿真启动 [{mode_str}] | {self.cfg['scene_name']}")]
            self._render_cameras_locked()

    def _collect_hud_range_targets_locked(self, active_cone: dict = None):
        """
        只读感知范围扫描（绝不参与控车！）：
          在设定范围 [0.25m, 4.50m] 前方、横向 |d| <= 2.2m 内，找出所有物体，
          输出 2D 前摄瞄准框列表 + 3D 地面雷达环列表，区分：
            - ACTIVE : 当前阶段真正参与控车的目标
            - SCAN   : 范围内赛道目标，仅提示不牵引
            - IGNORE : 范围内赛道白线外干扰物，仅提示不牵引
        """
        r_min, r_max = self.hud_scan_range
        w = self.world
        car = w.car
        stage = self.fsm.stage
        hud_targets = []
        rings_3d = []

        def _try_add(label: str, obj_s: float, obj_d: float, role: str, h_scale: float, w_ratio: float, ring_r: float = 0.22):
            ds = obj_s - car.s
            if not (r_min <= ds <= r_max) or abs(obj_d - car.d) > 2.3:
                return
            dist_m = math.hypot(ds, obj_d - car.d)
            wx, wz, _ = self._sd_to_xz(obj_s, obj_d)
            rings_3d.append({"x": round(wx, 3), "z": round(wz, 3), "r": ring_r, "role": role, "label": label})

            proj = self.renderer._project(w, obj_s, obj_d)
            if proj is None:
                return
            u, v_bot, x_cam = proj
            if not (10 <= u <= 630 and 218 <= v_bot <= 472):
                return
            bh = max(18, min(110, int(h_scale / max(x_cam, 0.35))))
            bw = max(16, int(bh * w_ratio))
            hud_targets.append({
                "label": label,
                "dist_m": round(dist_m, 2),
                "role": role,
                "box": (u - bw // 2, v_bot - bh, u + bw // 2, v_bot),
            })

        # 1. 赛道内双锥桶（仅在 STAGE_4_CONES 且为最近锁定桶时标 ACTIVE，其余时刻仅标 SCAN 绝不牵引！）
        for idx, (cs, cd) in enumerate(w.cones):
            is_active = False
            if stage == "STAGE_4_CONES" and active_cone is not None:
                proj = self.renderer._project(w, cs, cd)
                if proj is not None and abs(proj[0] - active_cone["cx"]) < 38:
                    is_active = True
            _try_add("CONE", cs, cd, "ACTIVE" if is_active else "SCAN", h_scale=38.0, w_ratio=0.92, ring_r=0.16)

        # 2. 斑马线 / 红绿灯 / 4号停车蓝挡板（在范围内自动标距提示，非对应阶段只标 SCAN）
        _try_add("ZEBRA", w.zebra_start, 0.0, "ACTIVE" if stage == "STAGE_2_ZEBRA" else "SCAN", h_scale=34.0, w_ratio=3.2, ring_r=0.45)
        _try_add("LAMP", w.traffic_light_s, 0.0, "ACTIVE" if stage == "STAGE_3_TRAFFIC" else "SCAN", h_scale=46.0, w_ratio=1.2, ring_r=0.35)
        blk_d = -0.30 if w.blocked_slot == "LEFT" else +0.30
        _try_add("BOARD", w.parking_start + 0.35, blk_d, "ACTIVE" if stage == "STAGE_5_PARKING" else "SCAN", h_scale=68.0, w_ratio=1.1, ring_r=0.30)

        # 3. 赛道旁随机干扰物（在测定范围内统一标 [IGN] 仅感知提示，绝不牵引小车！）
        kind_tag = {
            "spectator_blue": "SPEC-B",
            "spectator_red": "SPEC-R",
            "spectator_yellow": "SPEC-Y",
            "neighbor_cone": "N-CONE",
            "side_blue_board": "S-BOARD",
            "white_sign": "SIGN",
            "tree": "TREE",
            "red_banner": "BANNER",
            "yellow_banner": "BANNER",
            "tent": "TENT",
        }
        for item in w.distractors:
            k = item["kind"]
            h_sc = 34.0 if k == "neighbor_cone" else (65.0 if k in ("side_blue_board", "white_sign") else 95.0)
            w_rt = 0.9 if k == "neighbor_cone" else (0.55 if k.startswith("spectator_") else 1.0)
            _try_add(kind_tag.get(k, "SIDE"), item["s"], item["d"], "IGNORE", h_scale=h_sc, w_ratio=w_rt, ring_r=0.26)

        self.scan_rings_3d = rings_3d
        return hud_targets

    def _render_cameras_locked(self):
        front = self.renderer.render_front(self.world)
        gimbal = self.renderer.render_gimbal(self.world, self.gimbal.current_pitch, self.fsm.stage)

        # 在副本上叠加 AR 牵引带 / 白色预瞄准星 / 测定范围内全物体瞄准框（绝不污染送给 vision/ 的原始帧！）
        cone_det = None
        zebra_by = 0
        warn_edge = False
        target_x = None
        if self.fsm.stage == "STAGE_4_CONES":
            cone_det = self.fsm.cones.detect_nearest(
                front,
                left_line_x=self.fsm.lane.last_left_x,
                right_line_x=self.fsm.lane.last_right_x,
                row_edges=self.fsm.lane.last_row_edges,
            )
            if cone_det is not None:
                target_x = self.fsm.cones.compute_avoid_target_x(
                    cone_det,
                    left_line_x=self.fsm.lane.last_left_x,
                    right_line_x=self.fsm.lane.last_right_x,
                    locked_side=self.fsm.cone_avoid_side,
                    lane_center_x=self.fsm.lane.last_center,
                    row_edges=self.fsm.lane.last_row_edges,
                )
        elif self.fsm.stage == "STAGE_2_ZEBRA":
            zebra_by = getattr(self.fsm.zebra, "last_bottom_y", 0)
            target_x = self.fsm.lane.last_center
        else:
            target_x = self.fsm.lane.last_center
        warn_edge = abs(self.fsm.lane.last_error) > self.fsm.lane.half_width * 0.55

        range_targets = self._collect_hud_range_targets_locked(active_cone=cone_det)

        front_hud = draw_front_ar_hud(
            front,
            steer_deg=self.world.car.steer_deg,
            target_x=target_x,
            warn_edge=warn_edge,
            cone=cone_det,
            zebra_bottom_y=zebra_by,
            parking_slot=self.fsm.parking_target_slot,
            stage=self.fsm.stage,
            range_targets=range_targets,
            scan_range_m=self.hud_scan_range,
        )
        dist_tl = self.world.traffic_light_s - self.world.car.s
        gimbal_hud = draw_gimbal_ar_hud(
            gimbal,
            traffic_state=self.world.traffic_state,
            traffic_dist_m=dist_tl,
            gimbal_pitch=self.gimbal.current_pitch,
            stage=self.fsm.stage,
            lamp_circles=self.renderer.last_gimbal_lamps,
            qr_box=self.renderer.last_gimbal_qr_box,
        )

        ok1, b1 = cv2.imencode(".jpg", front_hud, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        ok2, b2 = cv2.imencode(".jpg", gimbal_hud, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
        if ok1:
            self.front_jpg = b1.tobytes()
        if ok2:
            self.gimbal_jpg = b2.tobytes()
        return front, gimbal

    def trigger_switch_auto_manual(self):
        with self._lock:
            if self.fsm.stage != "STAGE_0_REMOTE":
                return
            self.chassis.emergency_stop()
            self.udp_rx.lock_remote_permanently()
            if self.fsm.switch_remote_to_auto():
                in_z2 = self.world.zone2_start <= self.world.car.s <= self.world.zone2_end
                self.world.referee.zone2_switched_ok = in_z2
                tip = "（已精准停入 2 号黄框！）" if in_z2 else f"（注意：当前 s={self.world.car.s:.2f}m，2 号黄框为 5.0~6.6m）"
                self.events.append((round(self.sim_t, 2), "STAGE_0_REMOTE", f"手动触发 TCP SWITCH_AUTO -> 永久锁死遥控 {tip}"))

    def trigger_net_drop(self, duration_sec: float = 1.1):
        with self._lock:
            if self.fsm.stage != "STAGE_0_REMOTE":
                self.lock_toast = "当前已处于自主阶段（5G遥控通道已永久硬锁死）"
                self.lock_toast_until = time.monotonic() + 2.5
                return
            self.disconnect_until_t = self.sim_t + float(duration_sec)
            self.events.append((round(self.sim_t, 2), "STAGE_0_REMOTE", f"注入 5G 突发断网 ({duration_sec:.1f}s) -> 观测 0.3s 降速 / 0.8s 急停！"))

    def set_manual_keys(self, keys: dict):
        with self._lock:
            any_pressed = any(bool(keys.get(k, False)) for k in ("w", "s", "a", "d"))
            if any_pressed and self.udp_rx.remote_locked:
                self.udp_rx.ingest_packet(f"{self.remote_seq+1},1.0,10.0", now_t=self.sim_t)
                self.lock_toast = f"已拦截误触遥控（累计拦截 {self.udp_rx.blocked_after_lock} 次）-> 成功避免 +300s 核弹罚时！"
                self.lock_toast_until = time.monotonic() + 2.5
                return
            for k in ("w", "s", "a", "d"):
                if k in keys:
                    self.manual_keys[k] = bool(keys[k])

    def step_once(self):
        dt = 0.05
        with self._lock:
            if self.paused or self.world.referee.disqualified:
                return
            if self.fsm.stage == "STAGE_6_FINISH" and abs(self.world.car.v) < 0.01 and self.world.referee.parking_checked:
                return

            self.world.step_environment(dt, self.fsm.stage)
            front_frame, gimbal_frame = self._render_cameras_locked()
            self.sensors.yaw_deg = math.degrees(self.world.car.psi)
            voice_played = False

            if self.fsm.stage == "STAGE_0_REMOTE":
                self.fsm.sample_blue_board_bg(front_frame)
                if self.sim_t < self.disconnect_until_t:
                    # 模拟 5G 断网：停止送入心跳包，让两级看门狗接管
                    wd_st, spd, steer, _ = self.udp_rx.evaluate_command(now_t=self.sim_t)
                    if wd_st != self.watchdog_status and wd_st in ("WATCHDOG_L1", "WATCHDOG_L2"):
                        self.events.append((round(self.sim_t, 2), "STAGE_0_REMOTE", f"断网保护触发 {wd_st}: v={spd:.2f}m/s steer={steer:+.1f}°"))
                    self.watchdog_status = wd_st
                    self.chassis.drive(spd, steer)
                elif self.manual_stage0:
                    # 手动键盘 20Hz UDP 遥控模式
                    v_gear = float(self.cfg["control"]["speed_fast"]) if self.manual_gear == "fast" else float(self.cfg["control"]["speed_slow"])
                    rc_v = v_gear if self.manual_keys["w"] else (-0.6 if self.manual_keys["s"] else 0.0)
                    rc_steer = (-18.0 if self.manual_keys["a"] else 0.0) + (18.0 if self.manual_keys["d"] else 0.0)
                    self.remote_seq += 1
                    self.udp_rx.ingest_packet(f"{self.remote_seq},{rc_v:.2f},{rc_steer:.1f}", now_t=self.sim_t)
                    wd_st, spd, steer, _ = self.udp_rx.evaluate_command(now_t=self.sim_t)
                    self.watchdog_status = wd_st
                    self.chassis.drive(spd, steer)
                else:
                    # 自动演练第 1 阶段遥控进 2 号黄框
                    if self.world.car.s >= 5.75:
                        self.chassis.emergency_stop()
                        if abs(self.world.car.v) < 0.05:
                            self.udp_rx.lock_remote_permanently()
                            if self.fsm.switch_remote_to_auto():
                                self.world.referee.zone2_switched_ok = True
                                self.watchdog_status = "LOCKED"
                                self.events.append((round(self.sim_t, 2), "STAGE_0_REMOTE", "TCP SWITCH_AUTO 生效 -> 永久锁死遥控，进入蓝挡板锁"))
                    else:
                        self.remote_seq += 1
                        v_fast_rc = float(self.cfg["control"]["speed_fast"])
                        v_slow_rc = float(self.cfg["control"]["speed_slow"])
                        rc_v = v_fast_rc if self.world.car.s < 4.95 else v_slow_rc
                        rc_steer = max(-15.0, min(15.0, -self.world.car.d * 25.0 - self.world.car.psi * 35.0))
                        self.udp_rx.ingest_packet(f"{self.remote_seq},{rc_v:.2f},{rc_steer:.2f}", now_t=self.sim_t)
                        wd_st, spd, steer, _ = self.udp_rx.evaluate_command(now_t=self.sim_t)
                        self.watchdog_status = wd_st
                        self.chassis.drive(spd, steer)
            else:
                self.watchdog_status = "LOCKED"
                trip_cm = self.sensors.read_trip_distance_cm()
                yaw_deg = self.sensors.read_yaw_deg()
                act = self.fsm.step_auto(
                    front_frame,
                    gimbal_frame,
                    trip_distance_cm=trip_cm,
                    now_t=self.sim_t,
                    dt=dt,
                    yaw_deg=yaw_deg,
                )
                if act["reset_encoder"]:
                    self.sensors.reset_encoder_trip()
                if act["gimbal_pose"] == "TRAFFIC_UP":
                    self.gimbal.pose_traffic_light()
                elif act["gimbal_pose"] == "DRIVE":
                    self.gimbal.pose_drive()
                if act["play_voice"]:
                    self.voice.play_async()
                    voice_played = True
                if act["enter_finish_qr"]:
                    self.chassis.emergency_stop()
                    self.gimbal.pose_qr_scan(slot=act.get("qr_slot"))
                    self.video_streamer.set_profile("qr_hd")
                else:
                    self.chassis.drive(act["speed"], act["steer"])
                    if act.get("gimbal_delta") is not None:
                        dy, dp = act["gimbal_delta"]
                        self.gimbal.nudge_angles(dy, dp)

                if act["event_log"]:
                    self.events.append((round(self.sim_t, 2), self.fsm.stage, act["event_log"]))

                stall_act, stopped_sec = self.stall_wd.check(self.chassis.current_speed, self.fsm.stage, now_t=self.sim_t)
                if stall_act == "FORCE_ESCAPE":
                    esc_act = self.fsm.handle_stall_escape(now_t=self.sim_t)
                    if esc_act["gimbal_pose"] == "DRIVE":
                        self.gimbal.pose_drive()
                    elif esc_act["gimbal_pose"] == "TRAFFIC_UP":
                        self.gimbal.pose_traffic_light()
                    self.chassis.drive(esc_act["speed"], esc_act["steer"])
                    self.events.append((round(self.sim_t, 2), self.fsm.stage, f"停滞 {stopped_sec:.1f}s -> {esc_act['event_log']}"))
                    self.stall_wd.reset()

            curv = self.world.curvature_at(self.world.car.s)
            d_pulses = self.world.car.step(self.chassis.current_speed, self.chassis.current_steer, curv, dt)
            self.sensors.add_sim_pulses(d_pulses)
            self.wheel_spin_rad += (self.world.car.v * dt) / max(0.01, self.world.car.wheel_radius_m)

            wx, wz, _ = self._sd_to_xz(self.world.car.s, self.world.car.d)
            if not self.trail_pts or math.hypot(wx - self.trail_pts[-1][0], wz - self.trail_pts[-1][1]) >= 0.16:
                self.trail_pts.append((round(wx, 3), round(wz, 3)))
                if len(self.trail_pts) > 260:
                    self.trail_pts = self.trail_pts[-260:]

            self.world.referee.update(
                dt=dt,
                stage=self.fsm.stage,
                voice_played=voice_played,
                qr_hd_active=(self.video_streamer.active_profile_name == "qr_hd"),
                gimbal_pitch=self.gimbal.current_pitch,
            )
            self.sim_t += dt

    def get_state_dict(self) -> dict:
        with self._lock:
            w = self.world
            car = w.car
            wx, wz, th = self._sd_to_xz(car.s, car.d)
            yaw = th + car.psi

            cones_3d = []
            for cs, cd in w.cones:
                cx, cz, _ = self._sd_to_xz(cs, cd)
                cones_3d.append({"s": cs, "d": cd, "x": round(cx, 3), "z": round(cz, 3)})

            distractors_3d = []
            for item in w.distractors:
                dx, dz, dth = self._sd_to_xz(item["s"], item["d"])
                distractors_3d.append({
                    "kind": item["kind"],
                    "x": round(dx, 3),
                    "z": round(dz, 3),
                    "th": round(dth, 4),
                    "h": item["h"],
                })

            zb_x, zb_z, zb_th = self._sd_to_xz(w.zebra_start + 0.4, 0.0)
            tl_x, tl_z, tl_th = self._sd_to_xz(w.traffic_light_s, 0.0)
            z2_x, z2_z, z2_th = self._sd_to_xz((w.zone2_start + w.zone2_end) * 0.5, 0.0)
            pk_x, pk_z, pk_th = self._sd_to_xz((w.parking_start + w.parking_end) * 0.5, 0.0)

            bd_s = car.s + 0.32
            bd_x, bd_z, bd_th = self._sd_to_xz(bd_s, car.d)

            blk_d = -0.30 if w.blocked_slot == "LEFT" else +0.30
            open_d = +0.30 if w.blocked_slot == "LEFT" else -0.30
            pk_bd_x, pk_bd_z, _ = self._sd_to_xz(w.parking_start + 0.25, blk_d)
            qr_x, qr_z, _ = self._sd_to_xz(w.parking_end - 0.15, open_d)

            toast_msg = self.lock_toast if time.monotonic() < self.lock_toast_until else ""

            return {
                "version": VERSION,
                "preset": self.preset,
                "speed_tier": self.speed_tier,
                "env_mode": self.env_mode,
                "domain_rand": self.domain_rand,
                "distractor_group": self.distractor_group,
                "distractor_seed": self.distractor_seed,
                "distractor_count": len(distractors_3d),
                "scene_name": self.cfg["scene_name"],
                "paused": self.paused,
                "speed_mult": self.speed_mult,
                "manual_stage0": self.manual_stage0,
                "manual_gear": self.manual_gear,
                "watchdog_status": self.watchdog_status,
                "remote_locked": self.udp_rx.remote_locked,
                "toast": toast_msg,
                "stage": self.fsm.stage,
                "stage_idx": self.fsm.stage_idx,
                "track_color": w.track_color,
                "track_dir": w.track_dir,
                "lighting": w.lighting,
                "glare_washed_green": w.glare_washed_green,
                "lane_half_width": w.lane_half_width,
                "car": {
                    "s": round(car.s, 3),
                    "d": round(car.d, 3),
                    "x": round(wx, 3),
                    "z": round(wz, 3),
                    "yaw": round(yaw, 4),
                    "v": round(car.v, 2),
                    "steer_deg": round(car.steer_deg, 1),
                    "wheel_spin": round(self.wheel_spin_rad, 3),
                    "gimbal_pitch": round(self.gimbal.current_pitch, 1),
                    "video_profile": self.video_streamer.active_profile_name,
                    "in_zone2": (w.zone2_start <= car.s <= w.zone2_end),
                },
                "trail": self.trail_pts,
                "scan_rings": self.scan_rings_3d,
                "scan_range_m": list(self.hud_scan_range),
                "props": {
                    "centerline": self.track_centerline,
                    "zone2": {"x": round(z2_x, 3), "z": round(z2_z, 3), "th": round(z2_th, 4), "len": w.zone2_end - w.zone2_start},
                    "launch_board": {"active": w.board_active, "x": round(bd_x, 3), "z": round(bd_z, 3), "th": round(bd_th, 4)},
                    "zebra": {"x": round(zb_x, 3), "z": round(zb_z, 3), "th": round(zb_th, 4)},
                    "traffic_light": {"state": w.traffic_state, "x": round(tl_x, 3), "z": round(tl_z, 3), "th": round(tl_th, 4)},
                    "cones": cones_3d,
                    "distractors": distractors_3d,
                    "parking": {
                        "x": round(pk_x, 3), "z": round(pk_z, 3), "th": round(pk_th, 4),
                        "len": w.parking_end - w.parking_start,
                        "blocked_slot": w.blocked_slot, "open_slot": w.open_slot,
                        "board_x": round(pk_bd_x, 3), "board_z": round(pk_bd_z, 3),
                        "qr_x": round(qr_x, 3), "qr_z": round(qr_z, 3),
                    },
                },
                "referee": w.referee.summary(),
                "events": self.events[-10:],
            }

    def run_loop(self):
        while not self._stop_ev.is_set():
            t0 = time.monotonic()
            steps = max(1, int(round(self.speed_mult)))
            for _ in range(steps):
                self.step_once()
            dt_sleep = max(0.005, 0.05 - (time.monotonic() - t0))
            self._stop_ev.wait(dt_sleep)

    def stop(self):
        self._stop_ev.set()


def make_handler(engine: Live3DSimEngine, html_bytes: bytes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, content_type: str, data: bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", html_bytes)
            elif path == "/api/state":
                payload = json.dumps(engine.get_state_dict(), ensure_ascii=False).encode("utf-8")
                self._send(200, "application/json; charset=utf-8", payload)
            elif path == "/api/front.jpg":
                self._send(200, "image/jpeg", engine.front_jpg)
            elif path == "/api/gimbal.jpg":
                self._send(200, "image/jpeg", engine.gimbal_jpg)
            else:
                self._send(404, "text/plain; charset=utf-8", b"Not Found")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path != "/api/control":
                self._send(404, "text/plain", b"Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="ignore")
            try:
                cmd = json.loads(raw) if raw else {}
            except ValueError:
                cmd = {}

            action = cmd.get("action")
            if action == "toggle_pause":
                engine.paused = not engine.paused
            elif action == "restart":
                engine.reset(cmd.get("preset"), cmd.get("manual_stage0"))
                engine.paused = False
            elif action == "set_speed":
                engine.speed_mult = max(1.0, min(4.0, float(cmd.get("value", 1.0))))
            elif action == "set_preset":
                engine.reset(cmd.get("preset", "sunny"))
                engine.paused = False
            elif action == "set_speed_tier":
                engine.reset(speed_tier=cmd.get("tier", "sprint"))
                engine.paused = False
            elif action == "set_track_color":
                engine.reset(track_color=cmd.get("color", "red"))
                engine.paused = False
            elif action == "set_env_mode":
                engine.reset(env_mode=cmd.get("mode", "sunny"))
                engine.paused = False
            elif action == "toggle_domain_rand":
                engine.reset(domain_rand=(not engine.domain_rand))
                engine.paused = False
            elif action == "set_distractor":
                engine.reset(distractor_group=cmd.get("group", "chaos"))
                engine.paused = False
            elif action == "set_open_slot":
                # open_slot="LEFT" -> 蓝挡板放 RIGHT; open_slot="RIGHT" -> 蓝挡板放 LEFT
                open_s = str(cmd.get("slot", "RIGHT")).upper()
                blk_s = "RIGHT" if open_s == "LEFT" else "LEFT"
                engine.reset(blocked_slot=blk_s)
                engine.paused = False
            elif action == "randomize_distractors":
                # 同时随机切换干扰物位置与终点 4 号区停车空位（左/右交替或随机变化）
                new_seed = int(time.time() * 1000) % 100000
                cur_blk = engine.world.blocked_slot
                new_blk = "RIGHT" if cur_blk == "LEFT" else "LEFT"
                engine.reset(distractor_seed=new_seed, blocked_slot=new_blk)
                engine.paused = False
            elif action == "set_manual_mode":
                engine.reset(engine.preset, manual_stage0=bool(cmd.get("enabled", True)))
                engine.paused = False
            elif action == "manual_keys":
                engine.set_manual_keys(cmd.get("keys", {}))
            elif action == "set_gear":
                engine.manual_gear = "slow" if cmd.get("gear") == "slow" else "fast"
            elif action == "switch_auto":
                engine.trigger_switch_auto_manual()
            elif action == "inject_net_drop":
                engine.trigger_net_drop(float(cmd.get("sec", 1.1)))
            elif action == "toggle_stream":
                nxt = "remote_survival" if engine.video_streamer.active_profile_name == "remote_std" else "remote_std"
                engine.video_streamer.set_profile(nxt)

            self._send(200, "application/json; charset=utf-8", b'{"ok":true}')

    return Handler


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 实时 3D 仿真可视化服务器 Pro")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--preset", choices=["sunny", "cloudy", "glare", "sprint_sunny", "sprint_cloudy", "sprint_glare", "glare_green", "tl_stuck"], default="sprint_sunny")
    args = parser.parse_args()

    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_3d_viewer.html")
    with open(html_path, "rb") as f:
        html_bytes = f.read().replace(b"__SMARTCAR_VERSION__", VERSION.encode("utf-8"))

    engine = Live3DSimEngine(preset=args.preset)
    sim_thread = threading.Thread(target=engine.run_loop, daemon=True)
    sim_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, html_bytes))
    print("=" * 78)
    print(f"【smartcar_2026 {VERSION} 实时 3D 仿真可视化 Pro 已启动】")
    print(f"  请在 Windows 浏览器直接打开： http://192.168.64.128:{args.port}")
    print(f"  (若在本机直接访问：           http://127.0.0.1:{args.port})")
    print("  按 Ctrl+C 退出服务。")
    print("=" * 78)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在安全关闭 3D 仿真服务...")
    finally:
        engine.stop()
        server.server_close()


if __name__ == "__main__":
    main()
