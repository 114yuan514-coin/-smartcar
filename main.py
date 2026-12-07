#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smartcar_2026 唯一封版主入口（严禁赛场现场手改本文件逻辑！一切调参只改 configs/config_*.json）
用法：
  通过安检门启动（推荐）：
    python3 config_launcher.py --cfg configs/config_sunny.json --sim --run --max-ticks 20
  直接启动：
    python3 main.py --cfg configs/config_sunny.json --sim --max-ticks 20
"""

import argparse
import json
import os
import sys
import threading
import time

from drivers import DualCameraManager, ChassisDriver, ImuEncoderSensors, GimbalDriver, VoicePlayer
from fsm import RacePipelineFSM, StallWatchdog
from net import UdpRemoteReceiver, TcpAutoSwitchServer, AdaptiveVideoStreamer
from utils import LiteBlackbox
from utils.hud_overlay import draw_front_ar_hud


def run_smartcar(cfg: dict, project_root: str = ".", sim_mode: bool = True,
                 enable_net: bool = True, max_ticks: int = 0):
    net_cfg = cfg["network"]
    ctrl_cfg = cfg["control"]
    bb_cfg = cfg["blackbox"]

    blackbox = LiteBlackbox(
        log_dir=os.path.join(project_root, bb_cfg["log_dir"]),
        jpeg_quality=int(bb_cfg["jpeg_quality"]),
    )
    cameras = DualCameraManager(cfg, sim_mode=sim_mode)
    chassis = ChassisDriver(cfg, sim_mode=sim_mode)
    sensors = ImuEncoderSensors(cfg, sim_mode=sim_mode)
    gimbal = GimbalDriver(cfg, sim_mode=sim_mode)
    voice = VoicePlayer(cfg, project_root=project_root, sim_mode=sim_mode)
    video_streamer = AdaptiveVideoStreamer(cfg)

    fsm = RacePipelineFSM(cfg)
    stall_wd = StallWatchdog(
        max_auto_stop_sec=float(ctrl_cfg["max_stop_watchdog_sec"]),
        remote_warn_sec=float(net_cfg.get("remote_idle_warn_sec", 10.0)),
    )

    auth_token = str(net_cfg.get("frp_token", "") or "").strip()
    udp_rx = UdpRemoteReceiver(
        bind_ip="0.0.0.0",
        bind_port=int(net_cfg["local_ports"]["udp_ctrl"]),
        slow_sec=float(net_cfg["watchdog_slow_sec"]),
        stop_sec=float(net_cfg["watchdog_stop_sec"]),
        slow_scale=float(net_cfg.get("watchdog_slow_scale", 0.35)),
        auth_token=auth_token,
    )

    pacer = threading.Event()
    switch_auto_pending = threading.Event()
    video_profile_pending = {"name": None}

    def _on_tcp_switch_auto():
        # 后台 TCP 线程仅原子锁死 UDP 遥控并置位事件唤醒主线程；
        # 严禁在后台线程直接并发操作 FSM 与底盘串口，彻底消除多线程竞态！
        udp_rx.lock_remote_permanently()
        switch_auto_pending.set()
        pacer.set()

    def _on_tcp_video_profile(prof_name: str):
        video_profile_pending["name"] = prof_name
        pacer.set()

    tcp_sw = TcpAutoSwitchServer(
        bind_ip="0.0.0.0",
        bind_port=int(net_cfg["local_ports"]["tcp_switch"]),
        on_switch_auto=_on_tcp_switch_auto,
        auth_token=auth_token,
        on_video_profile=_on_tcp_video_profile,
    )

    if not cameras.open_all():
        blackbox.log_event("BOOT", "CAM_ERROR", "双摄打开失败，拒绝运行！")
        blackbox.close()
        raise RuntimeError("双摄打开失败，请检查 udev 绑定 /dev/cam_front 与 /dev/cam_gimbal")

    # 启动时静态零偏初始化（实车静止状态下采样 IMU 零偏）
    if not sim_mode:
        imu_samples = [sensors.read_yaw_deg() for _ in range(5)]
        sensors.calibrate_imu_bias(imu_samples)

    if enable_net:
        udp_rx.start()
        tcp_sw.start()
        video_streamer.start()

    from version import VERSION
    blackbox.log_event(
        fsm.stage,
        "BOOT",
        f"主控启动完成 | version={VERSION} | sim_mode={sim_mode} | carrier={net_cfg['carrier']} | cloud_ip={net_cfg['cloud_ip']}({net_cfg['cloud_ip_mode']}) | video_port={video_streamer.bound_port}",
    )

    loop_period = max(0.005, float(ctrl_cfg.get("main_loop_period_sec", 0.02)))
    tick = 0
    last_wd_status = None
    last_front_seq = -1
    last_gimbal_seq = -1
    last_auto_step_t = None
    last_remote_step_t = None
    cam_stale_logged = False
    gimbal_stale_logged = False
    try:
        while True:
            tick += 1
            now = time.monotonic()

            # 处理远控手动切图传档位指令（仅在非 FINISH 阶段生效，绝不覆盖 qr_hd）
            req_prof = video_profile_pending.get("name")
            if req_prof is not None:
                video_profile_pending["name"] = None
                if fsm.stage != "STAGE_6_FINISH" and req_prof in ("remote_std", "remote_survival"):
                    video_streamer.set_profile(req_prof)
                    blackbox.log_event(fsm.stage, "VIDEO_PROF", f"远控切换图传档位 -> {req_prof}")

            # 主线程原子处理 TCP SWITCH_AUTO（单线程拥有 FSM 与底盘写入权）
            if switch_auto_pending.is_set():
                switch_auto_pending.clear()
                chassis.emergency_stop()
                if fsm.switch_remote_to_auto():
                    last_auto_step_t = None
                    blackbox.log_event(
                        "STAGE_0_REMOTE",
                        "SWITCH_AUTO",
                        "收到 TCP SWITCH_AUTO：归0刹车 + 永久锁死UDP + 切入蓝挡板等待",
                    )

            front_frame, front_seq, front_age, front_stale = cameras.front.read_with_meta(now_t=now)
            gimbal_frame, gimbal_seq, gimbal_age, gimbal_stale = cameras.gimbal.read_with_meta(now_t=now)
            if front_frame is None:
                # 红线 2：空图或 USB 断流超时陈旧帧保护，立即安全急停并跳过本帧视觉
                chassis.emergency_stop()
                if front_stale and not cam_stale_logged:
                    cam_stale_logged = True
                    age_txt = "inf" if front_age == float("inf") else f"{front_age:.2f}s"
                    blackbox.log_event(
                        fsm.stage,
                        "CAM_STALE",
                        f"前摄无新帧/USB掉线超时(age={age_txt}) -> 触发急停保护！",
                    )
                if max_ticks > 0 and tick >= max_ticks:
                    break
                if not switch_auto_pending.is_set():
                    remain = max(0.001, loop_period - (time.monotonic() - now))
                    pacer.wait(remain)
                    pacer.clear()
                continue
            cam_stale_logged = False

            # 云台副摄掉线独立监测与告警（防止 STAGE_3_TRAFFIC 静默退回平视前摄导致仰角盲区闯红灯！）
            if gimbal_frame is None and gimbal_stale:
                if not gimbal_stale_logged:
                    gimbal_stale_logged = True
                    g_age_txt = "inf" if gimbal_age == float("inf") else f"{gimbal_age:.2f}s"
                    blackbox.log_event(
                        fsm.stage,
                        "GIMBAL_STALE",
                        f"云台副摄无新帧/USB掉线(age={g_age_txt}) -> 红绿灯阶段强制降速保护！",
                    )
            else:
                gimbal_stale_logged = False

            if fsm.stage == "STAGE_0_REMOTE":
                # 严格按真实新帧 + 0.15s 节流采样未插板空跑道蓝占比，避免 50Hz 重复塞帧压缩背景窗口！
                if front_seq != last_front_seq:
                    fsm.sample_blue_board_bg(front_frame, now_t=now)
                    last_front_seq = front_seq
                wd_status, spd, steer, silence = udp_rx.evaluate_command(now_t=now)
                dt_rem = (now - last_remote_step_t) if last_remote_step_t is not None else loop_period
                last_remote_step_t = now
                smooth_steer = fsm.smooth_remote_steer(steer, dt=dt_rem)
                chassis.drive(spd, smooth_steer)
                if wd_status != last_wd_status and wd_status in ("WATCHDOG_L1", "WATCHDOG_L2"):
                    blackbox.log_event(
                        fsm.stage,
                        wd_status,
                        f"5G遥控断联 {silence:.2f}s -> 自动输出 v={spd:.2f}, steer={smooth_steer:.1f}",
                    )
                last_wd_status = wd_status
            else:
                # 严格按真实新帧推进视觉状态机（防止 50Hz 主循环重复消费 30fps 同帧导致防抖缩水/PD微分归零）
                if fsm.stage == "STAGE_6_FINISH":
                    # 完赛高清扫码阶段仅在云台副摄产出真实新帧时触发微调与降曝，杜绝 50Hz/前摄帧重复微调导致舵机抖动！
                    has_new_frame = (gimbal_seq != last_gimbal_seq)
                    need_timer_tick = False
                else:
                    has_new_frame = (front_seq != last_front_seq) or (
                        fsm.stage == "STAGE_3_TRAFFIC" and gimbal_seq != last_gimbal_seq
                    )
                    need_timer_tick = (fsm.stage == "STAGE_2_ZEBRA" and fsm.zebra_stopping)
                if has_new_frame or need_timer_tick:
                    trip_cm = sensors.read_trip_distance_cm()
                    yaw_deg = sensors.read_yaw_deg()
                    dt_auto = (now - last_auto_step_t) if last_auto_step_t is not None else 0.05
                    act = fsm.step_auto(
                        front_frame,
                        gimbal_frame,
                        trip_distance_cm=trip_cm,
                        now_t=now,
                        dt=dt_auto,
                        yaw_deg=yaw_deg,
                    )
                    last_auto_step_t = now
                    last_front_seq = front_seq
                    last_gimbal_seq = gimbal_seq

                    if act["reset_encoder"]:
                        sensors.reset_encoder_trip()
                    if act["gimbal_pose"] == "TRAFFIC_UP":
                        gimbal.pose_traffic_light()
                    elif act["gimbal_pose"] == "DRIVE":
                        gimbal.pose_drive()
                    if act["play_voice"]:
                        voice.play_async()
                    if act["enter_finish_qr"]:
                        chassis.emergency_stop()
                        gimbal.pose_qr_scan(slot=act.get("qr_slot"))
                        qr_prof = cfg["network"]["video_profiles"]["qr_hd"]
                        cameras.set_gimbal_resolution(int(qr_prof["width"]), int(qr_prof["height"]))
                        exp_info = cameras.set_qr_low_exposure(int(cfg["camera"]["qr_manual_exposure"]))
                        video_streamer.set_profile("qr_hd")
                        blackbox.log_event(
                            fsm.stage,
                            "QR_FINISH_SETUP",
                            f"车位[{act.get('qr_slot')}]扫码云台到位 yaw={gimbal.current_yaw:+.1f}° pitch={gimbal.current_pitch:+.1f}° | exp={exp_info}",
                        )
                    else:
                        cmd_spd = act["speed"]
                        if fsm.stage == "STAGE_3_TRAFFIC" and gimbal_frame is None and cmd_spd > 0.0:
                            cmd_spd = min(cmd_spd, float(ctrl_cfg["speed_slow"]))
                        chassis.drive(cmd_spd, act["steer"])
                        if act.get("gimbal_delta") is not None:
                            dy, dp = act["gimbal_delta"]
                            gimbal.nudge_angles(dy, dp)
                        if act.get("qr_exposure_step"):
                            cameras.step_qr_exposure_async(-1)

                    if act["event_log"]:
                        blackbox.log_event(
                            fsm.stage,
                            "FSM_EVENT",
                            act["event_log"],
                            frame=front_frame if act["need_snapshot"] else None,
                            tag=fsm.stage.lower() if act["need_snapshot"] else None,
                        )

            # 全程停滞防 20s 判负看门狗（调用 FSM 统一脱困逻辑，与仿真 100% 一致）
            stall_act, stopped_sec = stall_wd.check(chassis.current_speed, fsm.stage, now_t=now)
            if stall_act == "FORCE_ESCAPE":
                esc_act = fsm.handle_stall_escape(now_t=now)
                if esc_act["gimbal_pose"] == "DRIVE":
                    gimbal.pose_drive()
                elif esc_act["gimbal_pose"] == "TRAFFIC_UP":
                    gimbal.pose_traffic_light()
                chassis.drive(esc_act["speed"], esc_act["steer"])
                blackbox.log_event(
                    fsm.stage,
                    "STALL_ESCAPE",
                    f"自主停滞达 {stopped_sec:.1f}s -> {esc_act['event_log']}",
                    frame=front_frame,
                    tag="stall_escape",
                )
                stall_wd.reset()

            # 5G 图传（仅在只读副本上叠加 AR HUD，绝不污染视觉原帧；弱网自动切 remote_survival）
            if fsm.stage == "STAGE_6_FINISH":
                stream_src = gimbal_frame if gimbal_frame is not None else front_frame
            else:
                stream_src = draw_front_ar_hud(
                    front_frame,
                    steer_deg=chassis.current_steer,
                    parking_slot=fsm.parking_target_slot,
                    stage=fsm.stage,
                )
            video_streamer.push_frame(stream_src, now_t=now)

            if max_ticks > 0 and tick >= max_ticks:
                break
            if not switch_auto_pending.is_set():
                remain = max(0.001, loop_period - (time.monotonic() - now))
                pacer.wait(remain)
                pacer.clear()
    except KeyboardInterrupt:
        blackbox.log_event(fsm.stage, "SHUTDOWN", "收到 KeyboardInterrupt，执行安全停车")
    finally:
        chassis.emergency_stop()
        fsm.npu_detector.stop()
        if enable_net:
            video_streamer.stop()
            udp_rx.stop()
            tcp_sw.stop()
        cameras.close_all()
        blackbox.log_event(fsm.stage, "EXIT", f"主程序安全退出 (ticks={tick}, log={blackbox.log_path})")
        blackbox.close()


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 唯一封版主入口")
    parser.add_argument("--cfg", required=True, help="JSON 配置文件路径")
    parser.add_argument("--sim", action="store_true", help="仿真模式（无实车硬件时使用）")
    parser.add_argument("--no-net", action="store_true", help="不绑定网络端口（仅离线视觉测试）")
    parser.add_argument("--max-ticks", type=int, default=0, help="运行固定步数后退出（0=持续运行）")
    parser.add_argument("--skip-check", action="store_true", help="跳过内置安检门（仅调试用，实车严禁开启）")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    cfg_path = args.cfg if os.path.isabs(args.cfg) else os.path.join(project_root, args.cfg)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if not args.skip_check:
        from config_launcher import validate_config
        errs, _, _, _ = validate_config(
            cfg,
            project_root=project_root,
            strict_real_cloud=False,
            check_live_net=not args.sim,
        )
        if errs:
            print("[main.py 内置安检门拦截!! 禁止绕过安检发车]:")
            for e in errs:
                print("  - " + e)
            sys.exit(2)

    run_smartcar(
        cfg=cfg,
        project_root=project_root,
        sim_mode=args.sim,
        enable_net=not args.no_net,
        max_ticks=args.max_ticks,
    )


if __name__ == "__main__":
    main()
