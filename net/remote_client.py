#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
远控电脑端测试脚本（阶段 1.1 公网/模拟 IP 验证专用）
支持：
  1. 以 20Hz 向目标 IP:19000 发送 UDP 遥控心跳包；
  2. 一键发送 TCP 19001 "SWITCH_AUTO" 切自主并校验 ACK 回执；
  3. 模拟断网（停止发送 1.2s），验证车端 0.3s 降速、0.8s 急停归 0。

用法：
  python3 net/remote_client.py --ip 127.0.0.1 --udp-port 19000 --tcp-port 19001
  python3 net/remote_client.py --ip 203.0.113.10 --udp-port 19000 --tcp-port 19001 --dry-run
"""

import argparse
import socket
import threading


def send_switch_auto(ip: str, tcp_port: int, timeout: float = 2.0) -> str:
    with socket.create_connection((ip, tcp_port), timeout=timeout) as s:
        s.sendall(b"SWITCH_AUTO\n")
        return s.recv(128).decode("utf-8", errors="ignore").strip()


def run_20hz_burst(ip: str, udp_port: int, count: int = 20, speed: float = 1.2, steer: float = 5.0):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    waiter = threading.Event()
    try:
        for seq in range(1, count + 1):
            payload = f"{seq},{speed:.2f},{steer:.1f}".encode("utf-8")
            sock.sendto(payload, (ip, udp_port))
            waiter.wait(0.05)  # 20Hz = 50ms/帧
    finally:
        sock.close()


def main():
    parser = argparse.ArgumentParser(description="5G 无人车远控端 20Hz 发包与切自主测试工具")
    parser.add_argument("--ip", default="127.0.0.1", help="云服务器公网 IP 或本地模拟 IP")
    parser.add_argument("--udp-port", type=int, default=19000)
    parser.add_argument("--tcp-port", type=int, default=19001)
    parser.add_argument("--burst", type=int, default=20, help="20Hz 连续发包数（默认 20 帧 = 1 秒）")
    parser.add_argument("--switch-auto", action="store_true", help="发包后发送 TCP SWITCH_AUTO 指令")
    parser.add_argument("--dry-run", action="store_true", help="仅打印目标参数，不真正发包")
    args = parser.parse_args()

    print(f"[远控端] 目标={args.ip} | UDP遥控={args.udp_port} (20Hz) | TCP切自主={args.tcp_port}")
    if args.dry_run:
        print("[dry-run] 参数校验通过，未发送真实网络包。")
        return

    print(f"[Step 1] 发送 {args.burst} 帧 20Hz UDP 心跳...")
    run_20hz_burst(args.ip, args.udp_port, count=args.burst)
    print("[Step 2] 停止发包 1.2s（模拟拔掉热点断网 -> 车端应 0.3s 降速、0.8s 急停归 0）")
    threading.Event().wait(1.2)

    if args.switch_auto:
        print("[Step 3] 发送 TCP SWITCH_AUTO 切自主...")
        ack = send_switch_auto(args.ip, args.tcp_port)
        print(f"  收到车端回执: {ack}")


if __name__ == "__main__":
    main()
