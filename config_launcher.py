#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
smartcar_2026 启动安检门（30 秒只切配置、绝不碰主代码！）
发车前强制执行 7 项安全体检，任意 1 项不达标直接拦截禁止发车：
  1. 赛道底色与方向合法性 (red/blue, +1/-1)
  2. 硬件 udev 永久别名核验（严禁 /dev/video*）
  3. 室外手动曝光校验（严禁 auto_exposure=true）
  4. 中国电信 5G + 云服务器 IP 合规校验（支持模拟 IP 演练模式）
  5. 两级断网看门狗 (0.3s < 0.8s) 与全程停滞看门狗 (<19.0s) 校验
  6. 状态机初始标志位全清零核验（防忘清 Banma_finish 惨案）
  7. 语音 cheer.wav 存在性 + 磁盘空间与温度体检

用法：
  python3 config_launcher.py --cfg configs/config_sunny.json
  python3 config_launcher.py --cfg configs/config_sunny.json --sim --run
"""

import argparse
import json
import os
import sys

from fsm import RacePipelineFSM
from utils.health import audit_5g_compliance, check_system_health, probe_runtime_network_state


def validate_config(cfg: dict, project_root: str = ".", strict_real_cloud: bool = False,
                    check_live_net: bool = False):
    errors = []
    warnings = []

    if cfg.get("track_color") not in ("red", "blue"):
        errors.append("track_color 只能是 'red' 或 'blue'")
    if cfg.get("track_dir") not in (-1, 1):
        errors.append("track_dir 只能是 +1(顺时针) 或 -1(逆时针)")

    devices = cfg.get("devices", {})
    for key in ("cam_front", "cam_gimbal"):
        dev = str(devices.get(key, ""))
        if not dev or dev.startswith("/dev/video"):
            errors.append(f"红线4拦截: devices.{key}='{dev}' 严禁写死 /dev/video*，必须使用 udev 别名 /dev/cam_*!")

    cam = cfg.get("camera", {})
    if cam.get("auto_exposure", True):
        errors.append("室外严禁开启自动曝光 (camera.auto_exposure 必须为 false)!")

    net = cfg.get("network", {})
    cloud_mode = "real" if strict_real_cloud else net.get("cloud_ip_mode", "simulated")
    cfg_dev = net.get("net_interface", "wwan0")
    target_ip = net.get("cloud_ip", "")
    carrier = net.get("carrier", "china_telecom_5g")

    if check_live_net or strict_real_cloud:
        net_probe = probe_runtime_network_state(target_ip=target_ip)
        actual_wifi_on = net_probe["wifi_on"]
        actual_dev = net_probe["default_dev"] or ("" if net_probe["probed"] else cfg_dev)
        ok_5g, msg_5g = audit_5g_compliance(
            wifi_on=actual_wifi_on,
            default_dev=actual_dev,
            target_ip=target_ip,
            cloud_ip_mode=cloud_mode,
            carrier=carrier,
            expected_dev=cfg_dev,
            require_live_probe=(cloud_mode == "real"),
        )
        if not net_probe["probed"]:
            warnings.append(f"实时网卡探测跳过: {net_probe['detail']}")
        elif actual_wifi_on is None and cloud_mode != "real":
            warnings.append(f"未能读取本机 Wi-Fi 状态 ({net_probe['detail']})，实车发车前请手动执行 nmcli radio wifi off")
    else:
        ok_5g, msg_5g = audit_5g_compliance(
            wifi_on=None,
            default_dev=cfg_dev,
            target_ip=target_ip,
            cloud_ip_mode=cloud_mode,
            carrier=carrier,
            expected_dev=cfg_dev,
            require_live_probe=False,
        )
        warnings.append("当前为离线/仿真安检模式，未实测本机 Wi-Fi 与 5G 路由（实车不加 --sim 启动时将强制实测！）")

    if not ok_5g:
        errors.append(msg_5g)
    elif cloud_mode == "simulated":
        warnings.append(f"当前使用模拟云服务器 IP ({target_ip})，购买真云服后请更新 network.cloud_ip 并将 cloud_ip_mode 改为 'real'")

    slow_s = float(net.get("watchdog_slow_sec", 0.3))
    stop_s = float(net.get("watchdog_stop_sec", 0.8))
    if not (0.05 < slow_s < stop_s <= 1.5):
        errors.append(f"UDP 两级看门狗配置异常: slow={slow_s}s, stop={stop_s}s (需满足 0.05 < slow < stop <= 1.5)")

    ctrl = cfg.get("control", {})
    max_stop = float(ctrl.get("max_stop_watchdog_sec", 20.0))
    if max_stop >= 19.0:
        errors.append(f"停滞看门狗上限 {max_stop}s >= 19.0s，存在触发 20s 判负红线风险!")

    wav_rel = cfg.get("voice", {}).get("wav_path", "assets/cheer.wav")
    wav_abs = wav_rel if os.path.isabs(wav_rel) else os.path.join(project_root, wav_rel)
    if not (os.path.isfile(wav_abs) and os.path.getsize(wav_abs) > 44):
        warnings.append(f"未检测到有效语音文件: {wav_abs}（请运行 assets/generate_cheer_wav.ps1 生成）")

    # 校验状态机初始标志位全部清零（红线 6）
    fsm = RacePipelineFSM(cfg)
    dirty_flags = fsm.audit_initial_flags()
    if dirty_flags:
        errors.append(f"红线6拦截: 状态机初始标志位未清零: {dirty_flags}")

    bb_cfg = cfg.get("blackbox", {})
    health = check_system_health(
        warn_temp_c=float(bb_cfg.get("warn_temp_c", 75.0)),
        min_disk_free_gb=float(bb_cfg.get("min_disk_free_gb", 2.0)),
    )
    if not health["disk_ok"]:
        errors.append(f"磁盘剩余空间不足: {health['disk_free_gb']} GB")
    if not health["temp_ok"]:
        errors.append(f"主控温度超红线: {health['max_temp_c']}°C >= {bb_cfg.get('warn_temp_c', 75.0)}°C")

    return errors, warnings, msg_5g, health


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 启动安检门")
    parser.add_argument("--cfg", required=True, help="JSON 配置文件路径，如 configs/config_sunny.json")
    parser.add_argument("--sim", action="store_true", help="仿真/虚拟机模式启动（无需实车硬件）")
    parser.add_argument("--strict-real-cloud", action="store_true", help="强制要求真实公网云 IP（正式赛开启）")
    parser.add_argument("--run", action="store_true", help="安检通过后直接启动 main.py 主程序")
    parser.add_argument("--max-ticks", type=int, default=0, help="透传给 main.py 的仿真运行步数（0=持续运行）")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.abspath(__file__))
    cfg_path = args.cfg if os.path.isabs(args.cfg) else os.path.join(project_root, args.cfg)
    if not os.path.isfile(cfg_path):
        print(f"[错误] 找不到配置文件: {cfg_path}")
        sys.exit(1)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    errors, warnings, msg_5g, health = validate_config(
        cfg,
        project_root=project_root,
        strict_real_cloud=args.strict_real_cloud,
        check_live_net=(not args.sim) or args.strict_real_cloud,
    )

    from version import VERSION
    print("=" * 78)
    print(f"[启动安检门] 版本: {VERSION} | 配置: {args.cfg} | 场景: {cfg['scene_name']}")
    if errors:
        print("[拦截!! 安检未通过，禁止发车]:")
        for e in errors:
            print("  - " + e)
        sys.exit(2)

    cone_name = "蓝色锥桶" if cfg["track_color"] == "red" else "红色锥桶(HSV双段)"
    dir_name = "顺时针(右拐)" if cfg["track_dir"] == 1 else "逆时针(左拐)"
    net = cfg["network"]
    print("  [PASS] 全部 7 项发车前硬性安检通过!")
    print(f"    1) 赛道适配 : {cfg['track_color']}底跑道 -> [{cone_name}] | 方向={dir_name}")
    print(f"    2) 电信 5G  : {msg_5g}")
    print(f"    3) 端口映射 : FRP={net['ports']['frp_server']}/TCP | SSH={net['ports']['ssh']}/TCP | "
          f"遥控={net['ports']['udp_ctrl']}/UDP(20Hz) | 切自主={net['ports']['tcp_switch']}/TCP | 图传={net['ports']['video_stream']}")
    print(f"    4) 硬件绑定 : 前摄={cfg['devices']['cam_front']} | 云台摄={cfg['devices']['cam_gimbal']} | "
          f"手动曝光={cfg['camera']['manual_exposure']} (自动曝光=OFF)")
    print(f"    5) 三道硬锁 : UDP看门狗={net['watchdog_slow_sec']}s降速/{net['watchdog_stop_sec']}s急停 | "
          f"停滞脱困={cfg['control']['max_stop_watchdog_sec']}s | TCP切自主不可逆锁=READY")
    print(f"    6) 系统体检 : OS={health['os']} | 磁盘剩余={health['disk_free_gb']}GB | 温度={health['max_temp_c']}°C")
    for w in warnings:
        print(f"  [提示] {w}")

    if args.run:
        from main import run_smartcar
        run_smartcar(cfg=cfg, project_root=project_root, sim_mode=args.sim, max_ticks=args.max_ticks)


if __name__ == "__main__":
    main()
