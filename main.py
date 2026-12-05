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

    udp_rx = UdpRemoteReceiver(
        bind_ip="0.0.0.0",
        bind_port=int(net_cfg["local_ports"]["udp_ctrl"]),
        slow_sec=float(net_cfg["watchdog_slow_sec"]),
        stop_sec=float(net_cfg["watchdog_stop_sec"]),
        slow_scale=float(net_cfg.get("watchdog_slow_scale", 0.35)),
    )

    def _on_tcp_switch_auto():
        chassis.emergency_stop()
        udp_rx.lock_remote_permanently()
        if fsm.switch_remote_to_auto():
            blackbox.log_event("STAGE_0_REMOTE", "SWITCH_AUTO", "收到 TCP SWITCH_AUTO：归0刹车 + 永久锁死UDP + 切入蓝挡板等待")

    tcp_sw = TcpAutoSwitchServer(
        bind_ip="0.0.0.0",
        bind_port=int(net_cfg["local_ports"]["tcp_switch"]),
        on_switch_auto=_on_tcp_switch_auto,
    )

    if not cameras.open_all():
        blackbox.log_event("BOOT", "CAM_ERROR", "双摄打开失败，拒绝运行！")
        raise RuntimeError("双摄打开失败，请检查 udev 绑定 /dev/cam_front 与 /dev/cam_gimbal")

    if enable_net:
        udp_rx.start()
        tcp_sw.start()

    blackbox.log_event(
        fsm.stage,
        "BOOT",
        f"主控启动完成 | sim_mode={sim_mode} | carrier={net_cfg['carrier']} | cloud_ip={net_cfg['cloud_ip']}({net_cfg['cloud_ip_mode']})",
    )

    pacer = threading.Event()
    tick = 0
    last_wd_status = None
    try:
        while True:
            tick += 1
            now = time.monotonic()

            front_frame = cameras.front.read()
            gimbal_frame = cameras.gimbal.read()
            if front_frame is None:
                # 红线 2：空图保护，立即安全降速并跳过本帧视觉
                chassis.emergency_stop()
                if max_ticks > 0 and tick >= max_ticks:
                    break
                pacer.wait(0.02)
                continue

            if fsm.stage == "STAGE_0_REMOTE":
                wd_status, spd, steer, silence = udp_rx.evaluate_command(now_t=now)
                chassis.drive(spd, steer)
                if wd_status != last_wd_status and wd_status in ("WATCHDOG_L1", "WATCHDOG_L2"):
                    blackbox.log_event(
                        fsm.stage,
                        wd_status,
                        f"5G遥控断联 {silence:.2f}s -> 自动输出 v={spd:.2f}, steer={steer:.1f}",
                    )
                last_wd_status = wd_status
            else:
                trip_cm = sensors.read_trip_distance_cm()
                act = fsm.step_auto(front_frame, gimbal_frame, trip_distance_cm=trip_cm, now_t=now)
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
                    gimbal.pose_qr_scan()
                    cameras.set_qr_low_exposure(int(cfg["camera"]["qr_manual_exposure"]))
                    video_streamer.set_profile("qr_hd")
                else:
                    chassis.drive(act["speed"], act["steer"])

                if act["event_log"]:
                    blackbox.log_event(
                        fsm.stage,
                        "FSM_EVENT",
                        act["event_log"],
                        frame=front_frame if act["need_snapshot"] else None,
                        tag=fsm.stage.lower() if act["need_snapshot"] else None,
                    )

            # 全程停滞防 20s 判负看门狗
            stall_act, stopped_sec = stall_wd.check(chassis.current_speed, fsm.stage, now_t=now)
            if stall_act == "FORCE_ESCAPE":
                esc_v = float(ctrl_cfg["speed_escape"])
                chassis.drive(esc_v, 0.0)
                blackbox.log_event(
                    fsm.stage,
                    "STALL_ESCAPE",
                    f"自主停滞达 {stopped_sec:.1f}s -> 强行低速脱困 v={esc_v:.2f}m/s 防20s判负!",
                    frame=front_frame,
                    tag="stall_escape",
                )
                stall_wd.reset()

            # 5G 图传（丢旧帧只发最新帧）
            if video_streamer.should_send_now(now_t=now):
                stream_src = gimbal_frame if fsm.stage == "STAGE_6_FINISH" else front_frame
                video_streamer.encode_latest_frame(stream_src)

            if max_ticks > 0 and tick >= max_ticks:
                break
            pacer.wait(0.02)  # 50Hz 主控节奏（非阻塞可唤醒等待）
    except KeyboardInterrupt:
        blackbox.log_event(fsm.stage, "SHUTDOWN", "收到 KeyboardInterrupt，执行安全停车")
    finally:
        chassis.emergency_stop()
        if enable_net:
            udp_rx.stop()
            tcp_sw.stop()
        cameras.close_all()
        blackbox.log_event(fsm.stage, "EXIT", f"主程序安全退出 (ticks={tick}, log={blackbox.log_path})")


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 唯一封版主入口")
    parser.add_argument("--cfg", required=True, help="JSON 配置文件路径")
    parser.add_argument("--sim", action="store_true", help="仿真模式（无实车硬件时使用）")
    parser.add_argument("--no-net", action="store_true", help="不绑定网络端口（仅离线视觉测试）")
    parser.add_argument("--max-ticks", type=int, default=0, help="运行固定步数后退出（0=持续运行）")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    cfg_path = args.cfg if os.path.isabs(args.cfg) else os.path.join(project_root, args.cfg)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    run_smartcar(
        cfg=cfg,
        project_root=project_root,
        sim_mode=args.sim,
        enable_net=not args.no_net,
        max_ticks=args.max_ticks,
    )


if __name__ == "__main__":
    main()
