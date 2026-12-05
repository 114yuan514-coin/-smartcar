#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2 号切换区可靠切自主指令服务端（TCP 19001）
收到 "SWITCH_AUTO" 后立即回调触发：
  1) 电机归 0 刹车；
  2) 不可逆锁死 UDP 遥控通道 (remote_locked = True)；
  3) 返回 "ACK_SWITCH_AUTO\n" 确认回执，状态机切入 STAGE_1_LAUNCH（等待蓝挡板）。
"""

import socket
import threading


class TcpAutoSwitchServer:
    def __init__(self, bind_ip: str = "0.0.0.0", bind_port: int = 19001, on_switch_auto=None):
        self.bind_ip = bind_ip
        self.bind_port = int(bind_port)
        self.on_switch_auto = on_switch_auto

        self._sock = None
        self._stop_ev = threading.Event()
        self._thread = None
        self.triggered = False

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.bind_ip, self.bind_port))
        self._sock.listen(4)
        self._sock.settimeout(0.1)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _accept_loop(self):
        while not self._stop_ev.is_set() and self._sock is not None:
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            with conn:
                conn.settimeout(1.0)
                try:
                    raw = conn.recv(256).decode("utf-8", errors="ignore").strip()
                except OSError:
                    continue

                if raw == "SWITCH_AUTO":
                    if not self.triggered:
                        self.triggered = True
                        if self.on_switch_auto is not None:
                            self.on_switch_auto()
                    try:
                        conn.sendall(b"ACK_SWITCH_AUTO\n")
                    except OSError:
                        pass
                elif raw == "PING":
                    try:
                        conn.sendall(b"PONG\n")
                    except OSError:
                        pass
                else:
                    try:
                        conn.sendall(b"ERR_UNKNOWN_CMD\n")
                    except OSError:
                        pass
