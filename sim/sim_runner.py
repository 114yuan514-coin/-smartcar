#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smartcar_2026 全赛程闭环仿真主引擎（纯 Python + OpenCV，VMware Ubuntu 秒跑！）

支持 3 大核心仿真模式：
  1. full-auto          : 全赛程 7 关真实像素视觉 + 阿克曼运动学闭环 + 2026 规则自动裁判计分；
  2. remote-interactive : 第一阶段 5G 20Hz 遥控交互演练（键盘控车 / 拔热点断网急停 / 一键切自主）；
  3. stress-suite       : 6 场极端工况魔鬼烤机（晴天/阴天蓝道顺时针/强逆光/弱网急停/红绿灯卡死16s脱困/NPU降级HSV）。

用法：
  python3 sim/sim_runner.py --mode full-auto --cfg configs/config_sunny.json
  python3 sim/sim_runner.py --mode full-auto --cfg configs/config_sunny.json --gui
  python3 sim/sim_runner.py --mode stress-suite
  python3 sim/sim_runner.py --mode remote-interactive --cfg configs/config_sunny.json
"""

import argparse
from collections import deque
import json
import math
import os
import socket
import sys
import threading

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2

from drivers.chassis import ChassisDriver
from drivers.gimbal import GimbalDriver
from drivers.sensors import ImuEncoderSensors
from drivers.audio import VoicePlayer
from fsm import RacePipelineFSM, StallWatchdog
from net import UdpRemoteReceiver, TcpAutoSwitchServer, AdaptiveVideoStreamer
from vision.npu_fallback import NpuHsvDualInsurance
from sim.world import RaceWorld
from sim.camera_renderer import SyntheticCameraRenderer


def load_cfg(cfg_rel_or_abs: str) -> dict:
    p = cfg_rel_or_abs if os.path.isabs(cfg_rel_or_abs) else os.path.join(PROJECT_ROOT, cfg_rel_or_abs)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_lighting_from_cfg(cfg_path: str) -> str:
    low = cfg_path.lower()
    if "cloudy" in low:
        return "cloudy"
    if "glare" in low:
        return "glare"
    return "sunny"


def run_closed_loop_episode(
    cfg: dict,
    lighting: str = "sunny",
    red_duration_sec: float = 4.5,
    blocked_slot: str = "LEFT",
    use_real_net_stage1: bool = True,
    inject_remote_disconnect: bool = False,
    glare_washed_green: bool = False,
    distractor_group: str = "spectators",
    seed: int = 2026,
    domain_rand: bool = False,
    encoder_slip_ratio: float = 0.0,
    cone_jitter_m: float = 0.0,
    cone_spacing_m: float = None,
    remote_latency_ms: float = 0.0,
    gui: bool = False,
    save_snaps: bool = True,
    tag: str = "run",
    max_sim_sec: float = 95.0,
) -> dict:
    """
    运行一轮完整 7 关闭环仿真：
      - 全程使用 SyntheticCameraRenderer 渲染真实 640x480 OpenCV 像素画面送入 vision/ 与 fsm/；
      - 第 1 阶段支持真实本机回环 UDP 20Hz + TCP 19001 SWITCH_AUTO 闭环（可选注入 5G 网络时延）；
      - 支持 domain_rand 域随机化（斑驳树影/颠簸俯仰/色温漂移/桶形畸变）与编码器打滑误差；
      - 返回 AutoReferee 完整成绩单与事件轨迹。
    """
    dt = 0.05  # 20Hz 固定物理与控制步长
    world = RaceWorld(
        cfg,
        lighting=lighting,
        red_duration_sec=red_duration_sec,
        blocked_slot=blocked_slot,
        glare_washed_green=glare_washed_green,
        distractor_group=distractor_group,
        seed=seed,
        domain_rand=domain_rand,
        encoder_slip_ratio=encoder_slip_ratio,
        cone_jitter_m=cone_jitter_m,
        cone_spacing_m=cone_spacing_m,
    )
    renderer = SyntheticCameraRenderer()

    chassis = ChassisDriver(cfg, sim_mode=True)
    sensors = ImuEncoderSensors(cfg, sim_mode=True)
    gimbal = GimbalDriver(cfg, sim_mode=True)
    voice = VoicePlayer(cfg, project_root=PROJECT_ROOT, sim_mode=True)
    video_streamer = AdaptiveVideoStreamer(cfg)

    fsm = RacePipelineFSM(cfg)
    stall_wd = StallWatchdog(
        max_auto_stop_sec=float(cfg["control"]["max_stop_watchdog_sec"]),
        remote_warn_sec=float(cfg["network"].get("remote_idle_warn_sec", 10.0)),
    )

    udp_rx = UdpRemoteReceiver(
        bind_ip="127.0.0.1",
        bind_port=0,  # 自动分配可用端口，避免冲突
        slow_sec=float(cfg["network"]["watchdog_slow_sec"]),
        stop_sec=float(cfg["network"]["watchdog_stop_sec"]),
        slow_scale=float(cfg["network"].get("watchdog_slow_scale", 0.35)),
    )

    events_log = []
    out_dir = os.path.join(PROJECT_ROOT, "sim_output", tag)
    if save_snaps:
        os.makedirs(out_dir, exist_ok=True)
    snapped_stages = set()

    def _on_switch_auto():
        chassis.emergency_stop()
        udp_rx.lock_remote_permanently()
        if fsm.switch_remote_to_auto():
            world.referee.zone2_switched_ok = True
            events_log.append((round(world.referee.sim_time, 2), "STAGE_0_REMOTE", "TCP SWITCH_AUTO 生效 -> 永久锁死UDP + 进蓝挡板锁"))

    tcp_sw = TcpAutoSwitchServer(bind_ip="127.0.0.1", bind_port=0, on_switch_auto=_on_switch_auto)

    # 真实绑定回环 UDP/TCP 以验证协议栈（也支持零 socket 纯逻辑步进）
    udp_sender = None
    udp_port = 0
    tcp_port = 0
    if use_real_net_stage1:
        udp_rx.start()
        tcp_sw.start()
        udp_port = udp_rx._sock.getsockname()[1]
        tcp_port = tcp_sw._sock.getsockname()[1]
        udp_sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    sim_t = 0.0
    remote_seq = 0
    disconnect_tested = False
    disconnect_l1_seen = False
    disconnect_l2_seen = False
    stall_escape_count = 0
    finish_hold_sec = 0.0
    board_bg_calibrated = False
    latency_steps = max(0, int(round((float(remote_latency_ms) / 1000.0) / dt)))
    remote_delay_q = deque()

    try:
        while sim_t < max_sim_sec:
            world.step_environment(dt, fsm.stage)
            front_frame = renderer.render_front(world)
            gimbal_frame = renderer.render_gimbal(world, gimbal.current_pitch, fsm.stage)
            sensors.yaw_deg = math.degrees(world.car.psi)

            voice_played_this_step = False

            if fsm.stage == "STAGE_0_REMOTE":
                fsm.sample_blue_board_bg(front_frame)
                # 模拟 5G 遥控操作手驾驶：沿中线平稳驶入 2 号黄框 (s ≈ 5.8m)
                if inject_remote_disconnect and (world.car.s >= 1.6 or getattr(world, "_disc_active", False)) and not disconnect_tested:
                    # 一旦触发断网即锁存持续 0.95s（不因高速滑过位置窗而提前恢复发包），完整实测 0.30s L1 与 0.80s L2
                    world._disc_active = True
                    if not hasattr(world, "_disc_t"):
                        world._disc_t = 0.0
                    world._disc_t += dt
                    wd_st, spd, steer, _ = udp_rx.evaluate_command(now_t=sim_t)
                    if wd_st == "WATCHDOG_L1":
                        disconnect_l1_seen = True
                    elif wd_st == "WATCHDOG_L2":
                        disconnect_l2_seen = True
                    chassis.drive(spd, steer)
                    if world._disc_t >= 0.95:
                        world._disc_active = False
                        disconnect_tested = True
                        events_log.append((round(sim_t, 2), "STAGE_0_REMOTE",
                                           f"5G断网演练完成: L1降速={disconnect_l1_seen}, L2急停={disconnect_l2_seen}"))
                elif world.car.s >= 5.75:
                    # 停稳在 2 号黄框 -> 发送真实 TCP SWITCH_AUTO
                    chassis.emergency_stop()
                    if abs(world.car.v) < 0.05:
                        if use_real_net_stage1:
                            with socket.create_connection(("127.0.0.1", tcp_port), timeout=1.0) as s:
                                s.sendall(b"SWITCH_AUTO\n")
                                ack = s.recv(64).decode("utf-8").strip()
                            assert ack == "ACK_SWITCH_AUTO", f"切自主失败: {ack}"
                            # 故意再发一条误触 UDP 包验证硬锁生效
                            udp_sender.sendto(b"999,1.5,15.0", ("127.0.0.1", udp_port))
                        else:
                            _on_switch_auto()
                else:
                    # 20Hz UDP 高速遥控直道冲刺 -> 进 2 号黄框前减速精准入框（支持 5G 链路时延队列仿真）
                    remote_seq += 1
                    v_fast_rc = float(cfg["control"]["speed_fast"])
                    v_slow_rc = float(cfg["control"]["speed_slow"])
                    rc_v = v_fast_rc if world.car.s < 4.95 else v_slow_rc
                    rc_steer = max(-15.0, min(15.0, -world.car.d * 25.0 - world.car.psi * 35.0))
                    pkt = f"{remote_seq},{rc_v:.2f},{rc_steer:.2f}"
                    if latency_steps > 0:
                        remote_delay_q.append(pkt)
                        if len(remote_delay_q) > latency_steps:
                            udp_rx.ingest_packet(remote_delay_q.popleft(), now_t=sim_t)
                    else:
                        udp_rx.ingest_packet(pkt, now_t=sim_t)
                    _, spd, steer, _ = udp_rx.evaluate_command(now_t=sim_t)
                    chassis.drive(spd, steer)
            else:
                trip_cm = sensors.read_trip_distance_cm()
                yaw_deg = sensors.read_yaw_deg()
                act = fsm.step_auto(
                    front_frame,
                    gimbal_frame,
                    trip_distance_cm=trip_cm,
                    now_t=sim_t,
                    dt=dt,
                    yaw_deg=yaw_deg,
                )

                if act["reset_encoder"]:
                    sensors.reset_encoder_trip()
                if act["gimbal_pose"] == "TRAFFIC_UP":
                    gimbal.pose_traffic_light()
                elif act["gimbal_pose"] == "DRIVE":
                    gimbal.pose_drive()
                if act["play_voice"]:
                    voice.play_async()
                    voice_played_this_step = True

                if act["enter_finish_qr"]:
                    chassis.emergency_stop()
                    gimbal.pose_qr_scan(slot=act.get("qr_slot"))
                    video_streamer.set_profile("qr_hd")
                else:
                    chassis.drive(act["speed"], act["steer"])
                    if act.get("gimbal_delta") is not None:
                        dy, dp = act["gimbal_delta"]
                        gimbal.nudge_angles(dy, dp)

                if act["event_log"]:
                    events_log.append((round(sim_t, 2), fsm.stage, act["event_log"]))

                # 自主停滞防 20s 判负看门狗（调用 FSM 统一脱困逻辑，与实车 main.py 100% 一致）
                stall_act, stopped_sec = stall_wd.check(chassis.current_speed, fsm.stage, now_t=sim_t)
                if stall_act == "FORCE_ESCAPE":
                    stall_escape_count += 1
                    esc_act = fsm.handle_stall_escape(now_t=sim_t)
                    if esc_act["gimbal_pose"] == "DRIVE":
                        gimbal.pose_drive()
                    elif esc_act["gimbal_pose"] == "TRAFFIC_UP":
                        gimbal.pose_traffic_light()
                    chassis.drive(esc_act["speed"], esc_act["steer"])
                    events_log.append((round(sim_t, 2), fsm.stage,
                                       f"停滞看门狗触发({stopped_sec:.1f}s) -> {esc_act['event_log']}"))
                    stall_wd.reset()

            # 推进阿克曼运动学与编码器脉冲
            curv = world.curvature_at(world.car.s)
            d_pulses = world.car.step(chassis.current_speed, chassis.current_steer, curv, dt)
            sensors.add_sim_pulses(d_pulses)

            # 更新 2026 官方自动裁判
            world.referee.update(
                dt=dt,
                stage=fsm.stage,
                voice_played=voice_played_this_step,
                qr_hd_active=(video_streamer.active_profile_name == "qr_hd"),
                gimbal_pitch=gimbal.current_pitch,
            )

            # 关键节点抓拍仪表盘（供离线复盘，绝不每帧存图！）
            if save_snaps and (fsm.stage not in snapped_stages):
                if fsm.stage != "STAGE_6_FINISH" or abs(world.car.v) < 0.02:
                    snapped_stages.add(fsm.stage)
                    dash = renderer.render_dashboard(
                        world, front_frame, gimbal_frame, fsm.stage,
                        world.car.v, world.car.steer_deg, video_streamer.active_profile_name,
                    )
                    ok_enc, buf = cv2.imencode(".jpg", dash, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok_enc:
                        snap_p = os.path.join(out_dir, f"{len(snapped_stages):02d}_{fsm.stage}.jpg")
                        with open(snap_p, "wb") as f_img:
                            f_img.write(buf.tobytes())

            if gui:
                dash = renderer.render_dashboard(
                    world, front_frame, gimbal_frame, fsm.stage,
                    world.car.v, world.car.steer_deg, video_streamer.active_profile_name,
                )
                cv2.imshow("smartcar_2026 Closed-Loop Simulator", dash)
                if (cv2.waitKey(15) & 0xFF) == ord("q"):
                    break

            if fsm.stage == "STAGE_6_FINISH":
                finish_hold_sec += dt
                if finish_hold_sec >= 0.8:
                    break

            if world.referee.disqualified:
                break

            sim_t += dt
    finally:
        if udp_sender is not None:
            udp_sender.close()
        if use_real_net_stage1:
            udp_rx.stop()
            tcp_sw.stop()
        if gui:
            cv2.destroyAllWindows()

    summary = world.referee.summary()
    summary["final_stage"] = fsm.stage
    summary["events"] = events_log
    summary["disconnect_l1"] = disconnect_l1_seen
    summary["disconnect_l2"] = disconnect_l2_seen
    summary["stall_escape_count"] = stall_escape_count
    summary["snap_dir"] = out_dir if save_snaps else None
    return summary


def print_scorecard(title: str, res: dict):
    print("=" * 82)
    print(f"【2026 自动裁判成绩单】 {title}")
    print("-" * 82)
    for t, stg, msg in res["events"]:
        print(f"  t={t:5.2f}s | [{stg:<15}] {msg}")
    print("-" * 82)
    verdict = "判负 (0分)" if res["disqualified"] else ("完美完赛" if res["t_penalty"] == 0 and res["qr_bonus"] == 5 else "完赛(有罚时)")
    print(f"  最终状态   : {res['final_stage']}  |  裁判裁定: 【{verdict}】")
    if res["disqualified"]:
        print(f"  判负原因   : {res['dq_reason']}")
    print(f"  时间结算   : T运行={res['t_run']:.2f}s  +  T加罚={res['t_penalty']:.1f}s  -  T红灯={res['t_red_credit']:.2f}s  =>  T有效={res['t_effective']:.2f}s")
    print(f"  单项核验   : 斑马线停={res['zebra_stop_sec']:.1f}s (距边={res['zebra_min_dist_cm']}cm) | 撞桶={res['cones_hit']} | 四轮入库={res['parking_ok']} | 扫码加分=+{res['qr_bonus']}")
    if res["penalties"]:
        print("  罚时明细   :")
        for pt, psec, preason in res["penalties"]:
            print(f"    - t={pt:5.2f}s | +{psec:.0f}s | {preason}")
    if res.get("snap_dir"):
        print(f"  关键帧回放 : {res['snap_dir']} (每阶段1张仪表盘拼图)")
    print("=" * 82)


def run_stress_suite():
    """验证项 3：12 场极端工况魔鬼烤机仿真（保底<30s + 国一冲刺<25s + 32干扰 + 假卡死 + 16s保命 + 域随机化 + 1.1m紧邻双桶）。"""
    print("\n" + "#" * 98)
    print("#  smartcar_2026 极端工况魔鬼烤机仿真套件（12 场全自动评测 | 含域随机化+1.1m紧邻双桶）")
    print("#" * 98)

    # (name, cfg_path, light, red_s, blk, drop_net, washed_green, dist_grp, max_teff, tag, extra_kw)
    scenarios = [
        ("烤机1: 保底档·正午晴天红道 (<30s)",          "configs/config_sunny.json",         "sunny",  4.5,  "LEFT",  False, False, "spectators",      30.0, "stress_1_sunny",       {}),
        ("烤机2: 保底档·阴天蓝道顺时针 (<30s)",        "configs/config_cloudy.json",        "cloudy", 4.5,  "RIGHT", False, False, "neighbor_props",  30.0, "stress_2_cloudy",      {}),
        ("烤机3: 保底档·斜逆光强反光 (<30s)",          "configs/config_glare.json",         "glare",  4.5,  "LEFT",  False, False, "foliage_banners", 30.0, "stress_3_glare",       {}),
        ("烤机4: 5G 弱网中途断联 (0.3s/0.8s急停)",     "configs/config_sunny.json",         "sunny",  4.0,  "RIGHT", True,  False, "spectators",      35.0, "stress_4_netdrop",     {}),
        ("烤机5: 红绿灯真硬件卡死 (16s脱困防判负)",    "configs/config_sunny.json",         "sunny",  999.0,"LEFT",  False, False, "spectators",      120.0,"stress_5_tlstuck",    {}),
        ("烤机6: 正午晒白绿灯假卡死 (0罚时恢复)",      "configs/config_glare.json",         "glare",  4.5,  "LEFT",  False, True,  "foliage_banners", 30.0, "stress_6_glare_green", {}),
        ("烤机7: 终极全混合32个路边干扰 (chaos)",      "configs/config_sunny.json",         "sunny",  4.5,  "RIGHT", False, False, "chaos",           30.0, "stress_7_chaos",       {}),
        ("烤机8: 国一冲刺档·红道+全混合干扰 (<23.5s)", "configs/config_sprint_sunny.json",  "sunny",  4.5,  "LEFT",  False, False, "chaos",           23.5, "stress_8_sprint_red",  {}),
        ("烤机9: 国一冲刺档·蓝道顺时针+干扰 (<23.5s)", "configs/config_sprint_cloudy.json", "cloudy", 4.5,  "RIGHT", False, False, "chaos",           23.5, "stress_9_sprint_blue", {}),
        ("烤机10: 域随机化(斑驳树影+颠簸+畸变+打滑)",  "configs/config_sunny.json",         "sunny",  4.5,  "LEFT",  False, False, "chaos",           32.0, "stress_10_domain_rand",
         {"domain_rand": True, "encoder_slip_ratio": -0.04, "cone_jitter_m": 0.12, "remote_latency_ms": 150.0, "seed": 9527}),
        ("烤机11: 极限紧邻双锥桶(间距1.1m+32干扰)",    "configs/config_sunny.json",         "sunny",  4.5,  "RIGHT", False, False, "chaos",           31.0, "stress_11_tight_cones",
         {"cone_spacing_m": 1.10, "seed": 2026}),
        ("烤机12: 冲刺变量环境(斜逆光+域随机+打滑<23.5s)", "configs/config_sprint_sunny.json", "glare", 4.5, "RIGHT", False, False, "chaos",           23.5, "stress_12_sprint_var",
         {"domain_rand": True, "encoder_slip_ratio": -0.04, "cone_jitter_m": 0.10, "remote_latency_ms": 150.0, "seed": 2027}),
        ("烤机13: 冲刺变量环境(蓝道+1.25m紧邻桶<23.5s)",   "configs/config_sprint_cloudy.json","cloudy",4.5, "LEFT",  False, False, "chaos",           23.5, "stress_13_sprint_tight",
         {"cone_spacing_m": 1.25, "domain_rand": True, "seed": 2028}),
    ]

    rows = []
    all_pass = True
    for idx, (name, cfg_path, light, red_s, blk, drop_net, washed_g, d_grp, max_teff, tag, extra_kw) in enumerate(scenarios, 1):
        print(f"  [运行中 {idx}/{len(scenarios)}] {name} ...", end="", flush=True)
        cfg = load_cfg(cfg_path)
        res = run_closed_loop_episode(
            cfg=cfg,
            lighting=light,
            red_duration_sec=red_s,
            blocked_slot=blk,
            inject_remote_disconnect=drop_net,
            glare_washed_green=washed_g,
            distractor_group=d_grp,
            gui=False,
            save_snaps=True,
            tag=tag,
            **extra_kw,
        )
        if tag == "stress_4_netdrop":
            ok = (not res["disqualified"]) and res["disconnect_l1"] and res["disconnect_l2"] and res["t_penalty"] == 0.0 and res["qr_bonus"] == 5 and res["final_stage"] == "STAGE_6_FINISH"
        elif tag == "stress_5_tlstuck":
            ok = (not res["disqualified"]) and res["stall_escape_count"] >= 1 and res["qr_bonus"] == 5 and res["final_stage"] == "STAGE_6_FINISH"
        else:
            ok = (
                (not res["disqualified"])
                and res["t_penalty"] == 0.0
                and res["qr_bonus"] == 5
                and res["t_effective"] < max_teff
                and res["final_stage"] == "STAGE_6_FINISH"
            )
        all_pass = all_pass and ok
        rows.append((name, ok, res))
        print(f" -> [{'PASS' if ok else 'FAIL'}] T_eff={res['t_effective']:.1f}s stage={res['final_stage']}", flush=True)

    # 附加项：6 TOPS NPU 推理超时自动无感降级 HSV
    cfg_s = load_cfg("configs/config_sunny.json")
    dual = NpuHsvDualInsurance(cfg_s)
    m1, _, _ = dual.select_output(True, 22.0, 250, 252)
    m2, _, _ = dual.select_output(True, 140.0, 250, 252)
    m3, out_val, fell = dual.select_output(False, 160.0, None, 254)
    npu_ok = (m1 == "AI_NPU") and (m2 == "AI_NPU_TEMP_HSV") and (m3 == "HSV_FALLBACK") and fell and (out_val == 254)
    all_pass = all_pass and npu_ok

    print("\n" + "=" * 98)
    print(f"{'烤机场景':<44} | {'结果':<6} | {'T有效':>7} | {'罚时':>5} | {'扫码':>4} | {'备注'}")
    print("-" * 98)
    for name, ok, res in rows:
        tag_str = "PASS" if ok else "FAIL"
        if "断联" in name:
            note = f"L1/L2={res['disconnect_l1']}/{res['disconnect_l2']}"
        elif "真硬件卡死" in name:
            note = f"保命脱困={res['stall_escape_count']}次"
        elif "假卡死" in name:
            note = "红灭+强光淡绿零罚恢复"
        elif "域随机化" in name:
            note = "树影+颠簸+畸变+150ms+4%打滑"
        elif "紧邻双锥桶" in name:
            note = f"间距1.1m抢断回正 | 撞桶={res['cones_hit']}"
        elif "冲刺档" in name:
            note = f"国一冲刺+32干扰 | 斑马={res['zebra_min_dist_cm']}cm"
        elif "chaos" in name:
            note = "32个路边混合干扰0误判"
        else:
            note = f"斑马线={res['zebra_min_dist_cm']}cm"
        print(f"{name:<44} | {tag_str:<6} | {res['t_effective']:6.1f}s | +{res['t_penalty']:3.0f}s | +{res['qr_bonus']:<3d} | {note}")
        if not ok:
            pen_brief = "; ".join(f"+{p[1]:.0f}s {p[2]}" for p in res["penalties"][:3]) or "无罚时"
            print(f"    [诊断] final_stage={res['final_stage']} | T_eff={res['t_effective']}s | DQ={res['disqualified']}({res['dq_reason']}) | {pen_brief}")
    print(f"{'烤机12: 6 TOPS NPU 超时(>80ms)无感切HSV':<44} | {'PASS' if npu_ok else 'FAIL':<6} | {'--':>7} | {'--':>5} | {'--':>4} | 连续2帧超限自动降级")
    print("=" * 98)
    print("烤机总评:", "ALL 12/12 STRESS TESTS PASSED! (保底<30s + 冲刺<25s + 1.1m紧邻双桶 + 域随机化全满贯!)" if all_pass else "存在未达标工况，请查看明细！")
    if not all_pass:
        sys.exit(1)


def run_remote_interactive(cfg: dict):
    """验证项 2：终端交互式 5G 遥控演练（无 GUI 也能在 SSH 终端直接演练 20Hz UDP + 切自主 + 断网急停）。"""
    print("=" * 78)
    print("【5G 远程遥控交互演练（20Hz UDP + 两级看门狗 + TCP 19001 切自主）】")
    print("  指令说明：")
    print("    w / s / a / d : 前进 / 停止 / 左打舵 / 右打舵")
    print("    1 / 2         : 切直道快档 (1.4m/s) / 弯道慢档 (0.5m/s)")
    print("    v             : 切换图传档位 (remote_std <-> remote_survival <1Mbps)")
    print("    k             : 模拟拔热点断网 1.0s，实时观测 0.3s 降速 / 0.8s 急停归 0")
    print("    auto          : 发送 TCP SWITCH_AUTO 切自主并测试硬锁拦截")
    print("    q             : 退出交互演练")
    print("=" * 78)

    world = RaceWorld(cfg, lighting="sunny")
    udp_rx = UdpRemoteReceiver(bind_ip="127.0.0.1", bind_port=0, slow_sec=0.30, stop_sec=0.80)
    streamer = AdaptiveVideoStreamer(cfg)
    chassis = ChassisDriver(cfg, sim_mode=True)

    def _on_sw():
        chassis.emergency_stop()
        udp_rx.lock_remote_permanently()

    tcp_sw = TcpAutoSwitchServer(bind_ip="127.0.0.1", bind_port=0, on_switch_auto=_on_sw)
    udp_rx.start()
    tcp_sw.start()
    tcp_port = tcp_sw._sock.getsockname()[1]

    gear_speed = 0.5
    steer_cmd = 0.0
    speed_cmd = 0.0
    seq = 0
    sim_t = 0.0

    try:
        while True:
            cmd = input(f"[s={world.car.s:4.2f}m d={world.car.d:+.2f}m stream={streamer.active_profile_name} lock={udp_rx.remote_locked}] > ").strip().lower()
            if cmd == "q":
                break
            elif cmd == "1":
                gear_speed = float(cfg["control"]["speed_fast"])
                print(f"  -> 切换直道快档: {gear_speed:.2f} m/s")
                continue
            elif cmd == "2":
                gear_speed = float(cfg["control"]["speed_slow"])
                print(f"  -> 切换弯道慢档: {gear_speed:.2f} m/s")
                continue
            elif cmd == "v":
                nxt = "remote_survival" if streamer.active_profile_name == "remote_std" else "remote_std"
                streamer.set_profile(nxt)
                p = streamer.active_profile
                print(f"  -> 图传切换为 {nxt}: {p['width']}x{p['height']}@{p['fps']}FPS (预估 {streamer.estimate_mbps(12 if nxt=='remote_survival' else 20):.2f} Mbps)")
                continue
            elif cmd == "k":
                print("  -> 模拟拔掉热点断网...")
                for dt_step in (0.35, 0.50):
                    sim_t += dt_step
                    st, v_out, a_out, sil = udp_rx.evaluate_command(now_t=sim_t)
                    chassis.drive(v_out, a_out)
                    print(f"     断联 {sil:.2f}s | 看门狗={st:<11} | 输出 v={v_out:.2f}m/s steer={a_out:+.1f}°")
                continue
            elif cmd == "auto":
                with socket.create_connection(("127.0.0.1", tcp_port), timeout=2.0) as s:
                    s.sendall(b"SWITCH_AUTO\n")
                    ack = s.recv(64).decode("utf-8").strip()
                ok_try, reason = udp_rx.ingest_packet(f"{seq+1},1.4,10.0", now_t=sim_t + 0.05)
                print(f"  -> TCP 回执={ack} | 永久硬锁={udp_rx.remote_locked} | 尝试误触遥控结果=({ok_try}, {reason})")
                continue
            elif cmd == "w":
                speed_cmd, steer_cmd = gear_speed, 0.0
            elif cmd == "s":
                speed_cmd, steer_cmd = 0.0, 0.0
            elif cmd == "a":
                speed_cmd, steer_cmd = gear_speed, -12.0
            elif cmd == "d":
                speed_cmd, steer_cmd = gear_speed, +12.0
            else:
                print("  未知指令，输入 w/s/a/d/1/2/v/k/auto/q")
                continue

            # 模拟 10 帧 (0.5s) 20Hz 控车步进
            for _ in range(10):
                seq += 1
                sim_t += 0.05
                ok, reason = udp_rx.ingest_packet(f"{seq},{speed_cmd:.2f},{steer_cmd:.1f}", now_t=sim_t)
                st, v_out, a_out, _ = udp_rx.evaluate_command(now_t=sim_t)
                chassis.drive(v_out, a_out)
                world.car.step(chassis.current_speed, chassis.current_steer, world.curvature_at(world.car.s), 0.05)
            print(f"  -> 执行状态={st} (ingest={reason}) | 车位 s={world.car.s:.2f}m, d={world.car.d:+.2f}m, v={world.car.v:.2f}m/s")
            if world.zone2_start <= world.car.s <= world.zone2_end:
                print("  [提示] 已进入 2 号黄框切换区！可输入 'auto' 一键切自主！")
    finally:
        udp_rx.stop()
        tcp_sw.stop()


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 全赛程闭环仿真主引擎")
    parser.add_argument("--mode", choices=["full-auto", "stress-suite", "remote-interactive"], default="full-auto")
    parser.add_argument("--cfg", default="configs/config_sunny.json", help="场景 JSON 配置文件")
    parser.add_argument("--blocked-slot", choices=["LEFT", "RIGHT"], default="LEFT", help="4号停车区蓝挡板所在格")
    parser.add_argument("--red-sec", type=float, default=4.5, help="红绿灯红灯时长(秒)")
    parser.add_argument("--distractors", choices=["none", "spectators", "neighbor_props", "foliage_banners", "chaos"], default="chaos", help="赛道旁随机干扰组")
    parser.add_argument("--gui", action="store_true", help="开启实时可视化窗口（需图形桌面）")
    args = parser.parse_args()

    if args.mode == "stress-suite":
        run_stress_suite()
        return

    cfg = load_cfg(args.cfg)
    if args.mode == "remote-interactive":
        run_remote_interactive(cfg)
        return

    lighting = infer_lighting_from_cfg(args.cfg)
    res = run_closed_loop_episode(
        cfg=cfg,
        lighting=lighting,
        red_duration_sec=args.red_sec,
        blocked_slot=args.blocked_slot,
        distractor_group=args.distractors,
        gui=args.gui,
        save_snaps=True,
        tag=f"full_{lighting}_{cfg['track_color']}",
    )
    print_scorecard(f"{cfg['scene_name']} (light={lighting}, blocked={args.blocked_slot})", res)
    if res["disqualified"] or res["t_penalty"] > 0 or res["qr_bonus"] != 5:
        sys.exit(1)


if __name__ == "__main__":
    main()
