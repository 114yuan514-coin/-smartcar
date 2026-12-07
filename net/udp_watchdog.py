#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5G 远程遥控 UDP 接收器 + 帧序号防乱序 + 两级断网看门狗 + 不可逆硬锁
严格对齐路线图阶段 1.1 指标：
  - 20Hz UDP 心跳发包，格式："seq,speed,steer"（如 "42,1.2,-8.5"）
  - 断网 >= 0.30s -> 第一级保护：立刻降速至 slow_scale (默认 35%) 并回正减缓冲击；
  - 断网 >= 0.80s -> 第二级保护：彻底急停归零 (speed=0.0, steer=0.0)；
  - 一旦 TCP 19001 切自主触发 lock_remote_permanently() -> 永久屏蔽所有 UDP 包（防 +300s 罚时！）。
"""

import socket
import threading
import time


class UdpRemoteReceiver:
    def __init__(self, bind_ip: str = "0.0.0.0", bind_port: int = 19000,
                 slow_sec: float = 0.30, stop_sec: float = 0.80, slow_scale: float = 0.35,
                 auth_token: str = ""):
        self.bind_ip = bind_ip
        self.bind_port = int(bind_port)
        self.slow_sec = float(slow_sec)
        self.stop_sec = float(stop_sec)
        self.slow_scale = float(slow_scale)
        self.auth_token = str(auth_token or "").strip()

        self._lock = threading.Lock()
        self._sock = None
        self._stop_ev = threading.Event()
        self._thread = None

        self.remote_locked = False          # 不可逆硬锁（红线 7）
        self.last_seq = -1
        self.last_rx_time = None
        self.raw_speed = 0.0
        self.raw_steer = 0.0
        self.dropped_out_of_order = 0
        self.blocked_after_lock = 0
        self.rejected_unauthorized = 0
        self.reconnected_sessions = 0
        self.rx_count = 0

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.bind_ip, self.bind_port))
        self._sock.settimeout(0.05)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._rx_loop, daemon=True)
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

    def lock_remote_permanently(self):
        """切自主后永久锁死遥控通道，单向不可逆！"""
        with self._lock:
            self.remote_locked = True
            self.raw_speed = 0.0
            self.raw_steer = 0.0

    def ingest_packet(self, msg: str, now_t: float = None):
        """
        解析单条 UDP 控制报文（支持单元测试直接调用与真实 socket 回调）。
        报文格式：
          - 无鉴权模式 (auth_token==""): "seq,speed,steer" 或 "seq,speed,steer,token"
          - 公网鉴权模式 (auth_token 非空): 必须携带第 4 段 "seq,speed,steer,<token>"
        重连保护：
          - 当断联已触发二级看门狗 (silence >= stop_sec) 或收到 seq==0 时，自动重置 last_seq，
            彻底杜绝远控端崩溃重启后 seq 从 1 重发导致永久 OUT_OF_ORDER 失联！
        """
        now = time.monotonic() if now_t is None else float(now_t)
        parts = msg.strip().split(",")
        if len(parts) not in (3, 4):
            return False, "BAD_FORMAT"

        try:
            seq = int(parts[0])
            speed = float(parts[1])
            steer = float(parts[2])
        except ValueError:
            return False, "BAD_VALUE"

        pkt_token = parts[3].strip() if len(parts) == 4 else ""

        with self._lock:
            if self.remote_locked:
                self.blocked_after_lock += 1
                return False, "LOCKED_BLOCKED"
            if self.auth_token and pkt_token != self.auth_token:
                self.rejected_unauthorized += 1
                return False, "UNAUTHORIZED"
            # 远控端重启恢复：已断联 >= stop_sec 后收到合法新包，自动重置序号基线
            if self.last_rx_time is not None and (now - self.last_rx_time) >= self.stop_sec and seq <= self.last_seq:
                self.last_seq = -1
                self.reconnected_sessions += 1
            if seq != 0 and seq <= self.last_seq:
                self.dropped_out_of_order += 1
                return False, "OUT_OF_ORDER"
            self.last_seq = seq
            self.last_rx_time = now
            self.raw_speed = speed
            self.raw_steer = steer
            self.rx_count += 1
            return True, "OK"

    def evaluate_command(self, now_t: float = None):
        """
        根据当前时刻评估两级看门狗输出：
        返回 (status, speed, steer, silence_sec)
          - LOCKED      : 已永久切自主，输出 (0, 0)
          - IDLE        : 尚未收到任何遥控心跳，安全停车 (0, 0)
          - NORMAL      : 正常 20Hz 心跳内 (< 0.30s)
          - WATCHDOG_L1 : 失联 0.30s ~ 0.80s -> 第一级降速保护
          - WATCHDOG_L2 : 失联 >= 0.80s -> 第二级急停归 0
        """
        now = time.monotonic() if now_t is None else float(now_t)
        with self._lock:
            if self.remote_locked:
                return "LOCKED", 0.0, 0.0, 0.0
            if self.last_rx_time is None:
                return "IDLE", 0.0, 0.0, 0.0

            silence = max(0.0, now - self.last_rx_time)
            if silence >= self.stop_sec:
                return "WATCHDOG_L2", 0.0, 0.0, silence
            if silence >= self.slow_sec:
                return "WATCHDOG_L1", self.raw_speed * self.slow_scale, self.raw_steer * 0.5, silence
            return "NORMAL", self.raw_speed, self.raw_steer, silence

    def _rx_loop(self):
        while not self._stop_ev.is_set() and self._sock is not None:
            try:
                data, _ = self._sock.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self.ingest_packet(data.decode("utf-8", errors="ignore"))
            except Exception:
                continue
