#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5G 远控操作台 & 公网联调客户端（支持鉴权 Token + 实时 19002 图传 + 20Hz UDP 遥控 + 一键切自主 + 弱网切档）

用法：
  1) 联调压测模式（发送 20Hz 心跳 + 模拟断网 + 可选切自主）：
     python3 net/remote_client.py --ip 127.0.0.1 --token smartcar2026_ct5g --switch-auto
  2) 实车 5G 遥控操作台模式（实时图传窗口 + WASD 控车 + 空格急停 + K 切自主 + 1/2 切图传档位）：
     python3 net/remote_client.py --ip <CLOUD_IP> --token smartcar2026_ct5g --console
  3) 一键切换车端图传档位：
     python3 net/remote_client.py --ip <CLOUD_IP> --token smartcar2026_ct5g --set-profile remote_survival
"""

import argparse
import socket
import threading

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

try:
    from net.video_stream import recv_frame
except ImportError:
    from video_stream import recv_frame


def send_tcp_cmd(ip: str, tcp_port: int, cmd: str, timeout: float = 2.0) -> str:
    with socket.create_connection((ip, tcp_port), timeout=timeout) as s:
        s.sendall((cmd.strip() + "\n").encode("utf-8"))
        return s.recv(128).decode("utf-8", errors="ignore").strip()


def send_switch_auto(ip: str, tcp_port: int, token: str = "", timeout: float = 2.0) -> str:
    cmd = f"SWITCH_AUTO:{token}" if token else "SWITCH_AUTO"
    return send_tcp_cmd(ip, tcp_port, cmd, timeout=timeout)


def send_video_profile(ip: str, tcp_port: int, profile: str, token: str = "", timeout: float = 2.0) -> str:
    cmd = f"VIDEO_PROFILE:{profile}:{token}" if token else f"VIDEO_PROFILE:{profile}"
    return send_tcp_cmd(ip, tcp_port, cmd, timeout=timeout)


def format_udp_packet(seq: int, speed: float, steer: float, token: str = "") -> bytes:
    if token:
        return f"{seq},{speed:.2f},{steer:.1f},{token}".encode("utf-8")
    return f"{seq},{speed:.2f},{steer:.1f}".encode("utf-8")


def run_20hz_burst(ip: str, udp_port: int, count: int = 20, speed: float = 1.2, steer: float = 5.0, token: str = ""):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    waiter = threading.Event()
    try:
        for seq in range(1, count + 1):
            sock.sendto(format_udp_packet(seq, speed, steer, token=token), (ip, udp_port))
            waiter.wait(0.05)  # 20Hz = 50ms/帧
    finally:
        sock.close()


def run_operator_console(ip: str, udp_port: int, tcp_port: int, video_port: int, token: str = "",
                         max_speed: float = 1.8, max_steer: float = 24.0):
    """5G 实时远控操作台（后台 TCP 图传接收 + 20Hz UDP 心跳发送 + OpenCV 实时 HUD 显示）。"""
    if cv2 is None or np is None:
        raise RuntimeError("--console 实时图传操作台需要安装 opencv-python 与 numpy")

    stop_ev = threading.Event()
    state_lock = threading.Lock()
    ctrl = {"speed": 0.0, "steer": 0.0, "auto_locked": False, "profile": "remote_std", "rx_frames": 0}
    latest_img = {"frame": None}

    def _video_rx_loop():
        waiter = threading.Event()
        while not stop_ev.is_set():
            sock = None
            try:
                sock = socket.create_connection((ip, video_port), timeout=2.0)
                while not stop_ev.is_set():
                    jpg = recv_frame(sock, timeout=2.0)
                    if jpg is None:
                        break
                    arr = np.frombuffer(jpg, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None:
                        with state_lock:
                            latest_img["frame"] = img
                            ctrl["rx_frames"] += 1
            except OSError:
                waiter.wait(0.4)
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass

    def _udp_tx_loop():
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        waiter = threading.Event()
        seq = 0
        try:
            while not stop_ev.is_set():
                with state_lock:
                    locked = ctrl["auto_locked"]
                    spd = ctrl["speed"]
                    st = ctrl["steer"]
                if not locked:
                    seq += 1
                    try:
                        sock.sendto(format_udp_packet(seq, spd, st, token=token), (ip, udp_port))
                    except OSError:
                        pass
                waiter.wait(0.05)  # 严格 20Hz 心跳
        finally:
            sock.close()

    t_vid = threading.Thread(target=_video_rx_loop, daemon=True)
    t_udp = threading.Thread(target=_udp_tx_loop, daemon=True)
    t_vid.start()
    t_udp.start()

    print("[5G 远控操作台] 按键: W/S=加减速  A/D=左右打舵  Space=急停归0  K=切自主(不可逆)  1=std档  2=survival档  Q=退出")
    win_name = "smartcar_2026 5G Remote Console"
    try:
        while not stop_ev.is_set():
            with state_lock:
                frame = latest_img["frame"].copy() if latest_img["frame"] is not None else None
                spd, st = ctrl["speed"], ctrl["steer"]
                locked, prof, rx_n = ctrl["auto_locked"], ctrl["profile"], ctrl["rx_frames"]
            if frame is None:
                frame = np.zeros((360, 480, 3), dtype=np.uint8)
                cv2.putText(frame, f"Connecting 5G Video {ip}:{video_port} ...", (24, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 255), 2)
            status_line = f"{'AUTO_LOCKED' if locked else 'REMOTE_20Hz'} | v={spd:+.2f}m/s steer={st:+.1f} | {prof} | rx={rx_n}"
            cv2.putText(frame, status_line, (10, frame.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 160), 1, cv2.LINE_AA)
            cv2.imshow(win_name, frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                with state_lock:
                    ctrl["speed"] = 0.0
                    ctrl["steer"] = 0.0
            elif key in (ord("w"), ord("W")):
                with state_lock:
                    ctrl["speed"] = min(max_speed, round(ctrl["speed"] + 0.25, 2))
            elif key in (ord("s"), ord("S")):
                with state_lock:
                    ctrl["speed"] = max(-max_speed * 0.5, round(ctrl["speed"] - 0.25, 2))
            elif key in (ord("a"), ord("A")):
                with state_lock:
                    ctrl["steer"] = max(-max_steer, round(ctrl["steer"] - 4.0, 1))
            elif key in (ord("d"), ord("D")):
                with state_lock:
                    ctrl["steer"] = min(max_steer, round(ctrl["steer"] + 4.0, 1))
            elif key in (ord("k"), ord("K")):
                ack = send_switch_auto(ip, tcp_port, token=token)
                print(f"[切自主] 车端回执: {ack}")
                if ack == "ACK_SWITCH_AUTO":
                    with state_lock:
                        ctrl["auto_locked"] = True
                        ctrl["speed"] = 0.0
                        ctrl["steer"] = 0.0
            elif key == ord("1"):
                ack = send_video_profile(ip, tcp_port, "remote_std", token=token)
                print(f"[图传切档] {ack}")
                with state_lock:
                    ctrl["profile"] = "remote_std"
            elif key == ord("2"):
                ack = send_video_profile(ip, tcp_port, "remote_survival", token=token)
                print(f"[图传切档] {ack}")
                with state_lock:
                    ctrl["profile"] = "remote_survival"
    finally:
        stop_ev.set()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="5G 无人车远控端操作台与联调工具")
    parser.add_argument("--ip", default="127.0.0.1", help="云服务器公网 IP 或本地模拟 IP")
    parser.add_argument("--udp-port", type=int, default=19000)
    parser.add_argument("--tcp-port", type=int, default=19001)
    parser.add_argument("--video-port", type=int, default=19002)
    parser.add_argument("--token", default="", help="鉴权 Token（与 config.network.frp_token 一致）")
    parser.add_argument("--console", action="store_true", help="启动实时 5G 图传 + 键盘遥控操作台")
    parser.add_argument("--set-profile", choices=["remote_std", "remote_survival"], default="", help="远程切换车端图传档位")
    parser.add_argument("--burst", type=int, default=20, help="20Hz 连续发包数（默认 20 帧 = 1 秒）")
    parser.add_argument("--switch-auto", action="store_true", help="发包后发送 TCP SWITCH_AUTO 指令")
    parser.add_argument("--dry-run", action="store_true", help="仅打印目标参数，不真正发包")
    args = parser.parse_args()

    print(f"[远控端] 目标={args.ip} | UDP={args.udp_port} | TCP={args.tcp_port} | VIDEO={args.video_port} | token={'SET' if args.token else 'NONE'}")
    if args.dry_run:
        print("[dry-run] 参数校验通过，未发送真实网络包。")
        return

    if args.console:
        run_operator_console(args.ip, args.udp_port, args.tcp_port, args.video_port, token=args.token)
        return

    if args.set_profile:
        ack = send_video_profile(args.ip, args.tcp_port, args.set_profile, token=args.token)
        print(f"[图传切档] 车端回执: {ack}")
        return

    print(f"[Step 1] 发送 {args.burst} 帧 20Hz UDP 心跳...")
    run_20hz_burst(args.ip, args.udp_port, count=args.burst, token=args.token)
    print("[Step 2] 停止发包 1.2s（模拟拔掉热点断网 -> 车端应 0.3s 降速、0.8s 急停归 0）")
    threading.Event().wait(1.2)

    if args.switch_auto:
        print("[Step 3] 发送 TCP SWITCH_AUTO 切自主...")
        ack = send_switch_auto(args.ip, args.tcp_port, token=args.token)
        print(f"  收到车端回执: {ack}")


if __name__ == "__main__":
    main()
