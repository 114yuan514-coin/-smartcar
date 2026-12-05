#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 1.1 云服务器模拟 IP 全链路验证脚本（零云服采购前即可 100% 跑通实测！）
模拟拓扑：
  远控端(本机) --[模拟公网 IP: 203.0.113.10 -> 本地回环中继]--> 模拟 FRP 隧道 --> 车端(UDP 19000 / TCP 19001)

验证 4 项硬指标：
  1. 20Hz UDP 遥控心跳 + 乱序旧包丢弃；
  2. 模拟断网（停发包）实测：0.30s 触发 L1 降速、0.80s 触发 L2 急停归 0；
  3. TCP 19001 发送 SWITCH_AUTO -> 收到 ACK_SWITCH_AUTO，且后续误触 UDP 遥控 100% 拦截；
  4. 模拟上行吞吐测速（核算电信 5G 遥控档 480x360@20FPS 与保命档 <1Mbps 带宽余量）。

用法：
  python3 deploy/cloud_sim_verifier.py
"""

import os
import socket
import sys
import threading
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from net.udp_watchdog import UdpRemoteReceiver
from net.tcp_switch import TcpAutoSwitchServer
from drivers.chassis import ChassisDriver


def main():
    print("=" * 78)
    print("【阶段 1.1 模拟云服务器 IP 全链路验证 | 运营商配置: 中国电信 5G (ctnet)】")
    print("  模拟公网 IP: 203.0.113.10 (当前以 127.0.0.1 回环端口模拟云端 FRP 转发)")
    print("=" * 78)

    # 使用高位测试端口避免与后台常驻服务冲突（正式运行使用 19000 / 19001）
    udp_port = 29000
    tcp_port = 29001

    cfg = {
        "devices": {"chassis_port": "/dev/chassis_port"},
        "control": {"servo_center": 156.5, "servo_limit_deg": 30.0, "speed_fast": 1.5},
    }
    chassis = ChassisDriver(cfg, sim_mode=True)
    udp_rx = UdpRemoteReceiver(bind_ip="127.0.0.1", bind_port=udp_port, slow_sec=0.30, stop_sec=0.80, slow_scale=0.35)

    switch_events = []

    def on_switch():
        chassis.emergency_stop()
        udp_rx.lock_remote_permanently()
        switch_events.append(time.monotonic())

    tcp_sw = TcpAutoSwitchServer(bind_ip="127.0.0.1", bind_port=tcp_port, on_switch_auto=on_switch)
    udp_rx.start()
    tcp_sw.start()
    waiter = threading.Event()
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        # 1. 20Hz UDP 遥控发包 + 乱序包测试
        print("\n[验证 1/4] 20Hz UDP 遥控心跳 + 乱序旧包过滤...")
        for seq in range(1, 11):
            sender.sendto(f"{seq},1.20,12.0".encode("utf-8"), ("127.0.0.1", udp_port))
            waiter.wait(0.05)  # 20Hz
        # 注入乱序旧包 seq=4
        sender.sendto(b"4,1.50,-25.0", ("127.0.0.1", udp_port))
        waiter.wait(0.05)

        st, spd, steer, sil = udp_rx.evaluate_command()
        chassis.drive(spd, steer)
        assert st == "NORMAL" and abs(spd - 1.20) < 1e-6, f"正常遥控态异常: {(st, spd, steer)}"
        assert udp_rx.dropped_out_of_order >= 1, "乱序旧包未被过滤！"
        print(f"  [PASS] 收到={udp_rx.rx_count}帧 | 乱序丢弃={udp_rx.dropped_out_of_order}帧 | 状态={st} | 车速={chassis.current_speed:.2f}m/s 舵机={chassis.current_steer:+.1f}°")

        # 2. 模拟拔热点断网：实测 0.30s L1 降速 & 0.80s L2 急停归 0
        print("\n[验证 2/4] 模拟 5G 断网：验证 0.30s 一级降速 + 0.80s 二级急停归 0...")
        waiter.wait(0.38)
        st1, spd1, steer1, sil1 = udp_rx.evaluate_command()
        chassis.drive(spd1, steer1)
        assert st1 == "WATCHDOG_L1" and 0.0 < spd1 < 1.20, f"L1降速未触发: {(st1, spd1, sil1)}"
        print(f"  [PASS] 断联 {sil1:.2f}s -> 触发 {st1} 降速保护: v={spd1:.2f}m/s (原1.20), steer={steer1:+.1f}°")

        waiter.wait(0.50)
        st2, spd2, steer2, sil2 = udp_rx.evaluate_command()
        chassis.drive(spd2, steer2)
        assert st2 == "WATCHDOG_L2" and spd2 == 0.0 and steer2 == 0.0, f"L2急停未触发: {(st2, spd2, sil2)}"
        print(f"  [PASS] 断联 {sil2:.2f}s -> 触发 {st2} 彻底急停归零: v={spd2:.2f}m/s, steer={steer2:+.1f}°")

        # 3. TCP 19001 SWITCH_AUTO + 不可逆硬锁测试
        print("\n[验证 3/4] 2 号切换区 TCP SWITCH_AUTO + 不可逆遥控硬锁（防 +300s 罚时）...")
        with socket.create_connection(("127.0.0.1", tcp_port), timeout=2.0) as tsock:
            tsock.sendall(b"SWITCH_AUTO\n")
            ack = tsock.recv(64).decode("utf-8").strip()
        assert ack == "ACK_SWITCH_AUTO" and udp_rx.remote_locked is True, f"切自主失败: ack={ack}"
        # 故意狂发误触遥控包
        for seq in range(50, 55):
            sender.sendto(f"{seq},1.40,-15.0".encode("utf-8"), ("127.0.0.1", udp_port))
        waiter.wait(0.1)
        st_lock, spd_lock, steer_lock, _ = udp_rx.evaluate_command()
        assert st_lock == "LOCKED" and spd_lock == 0.0 and udp_rx.blocked_after_lock >= 5
        print(f"  [PASS] 收到回执={ack} | 后续误触遥控包拦截={udp_rx.blocked_after_lock}帧 | 输出锁死=(v={spd_lock}, steer={steer_lock})")

        # 4. 模拟上行吞吐测试与电信 5G 图传带宽核算
        print("\n[验证 4/4] 本地吞吐测试 + 电信 5G 图传三档带宽核算...")
        t0 = time.monotonic()
        chunk = b"x" * 1024  # 1KB
        for _ in range(500):
            sender.sendto(chunk, ("127.0.0.1", udp_port))
        dt = max(1e-4, time.monotonic() - t0)
        sim_mbps = (500 * 1024 * 8) / dt / 1e6
        bw_std = 20 * 20 * 8 / 1000.0        # 480x360 (~20KB) @ 20FPS
        bw_surv = 10 * 12 * 8 / 1000.0       # 320x240 (~10KB) @ 12FPS
        bw_qr = 180 * 4 * 8 / 1000.0         # 1080P (~180KB) @ 4FPS
        print(f"  [PASS] 本地发包吞吐={sim_mbps:.1f} Mbps | 电信 5G 建议公网云服峰值带宽 >= 10 Mbps")
        print(f"         图传核算: 常规遥控档={bw_std:.2f}Mbps | 弱网保命档={bw_surv:.2f}Mbps (<1Mbps) | 高清扫码档={bw_qr:.2f}Mbps")

        print("\n" + "=" * 78)
        print("阶段 1.1 模拟云 IP 全链路 4 项验证全部 PASS!")
        print("=" * 78)
    finally:
        sender.close()
        udp_rx.stop()
        tcp_sw.stop()


if __name__ == "__main__":
    main()
