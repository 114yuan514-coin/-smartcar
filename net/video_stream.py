#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
5G 低延迟自适应图传编码与三档切换器（端口 19002）
  - remote_std      : 480x360 @ 20FPS（常规 5G 遥控低延迟档，约 2.5~3.2 Mbps）
  - remote_survival : 320x240 @ 12FPS（弱网/基站拥堵 <1Mbps 保命档）
  - qr_hd           : 1920x1080 @ 4FPS（4 号停车区 FINISH 高清扫码档）
核心原则：丢旧帧只发最新帧，绝不积压延迟！
"""

import socket
import struct
import threading
import time

try:
    import cv2
except ImportError:
    cv2 = None


def recv_frame(sock: socket.socket, timeout: float = 2.0):
    """客户端辅助函数：从 TCP 长度前缀流中接收单帧 JPEG 字节；断开/超时返回 None。"""
    sock.settimeout(timeout)

    def _recv_exact(n: int):
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    hdr = _recv_exact(4)
    if hdr is None:
        return None
    (length,) = struct.unpack("!I", hdr)
    if length == 0 or length > 8 * 1024 * 1024:
        return None
    return _recv_exact(length)


class AdaptiveVideoStreamer:
    """
    5G 低延迟三档图传服务端（TCP 长度前缀帧 + maxlen=1 丢旧帧只发最新帧）：
      - 主循环调用 push_frame(frame) 仅做轻量编码并覆盖单槽缓存，绝不阻塞控制回路；
      - 后台线程监听 local_ports.video_stream (默认 19002)，客户端弱网卡顿时自动丢弃旧帧或断开重连。
    """

    def __init__(self, cfg: dict, bind_ip: str = "0.0.0.0", bind_port: int = None):
        net_cfg = cfg["network"]
        self.profiles = net_cfg["video_profiles"]
        self.active_profile_name = "remote_std"
        self.bind_ip = bind_ip
        self.bind_port = (
            int(net_cfg.get("local_ports", {}).get("video_stream", 19002))
            if bind_port is None
            else int(bind_port)
        )
        self.bound_port = 0

        self._last_send_t = 0.0
        self.sent_frames = 0
        self.tx_frames = 0
        self.dropped_frames = 0
        self.total_bytes = 0
        self.auto_adapt = True
        self.auto_downgraded = False
        self._consec_drops = 0
        self._consec_slow_sends = 0
        self._consec_fast_sends = 0

        self._lock = threading.Lock()
        self._latest_jpg = None
        self._latest_seq = 0
        self._frame_ev = threading.Event()
        self._stop_ev = threading.Event()

        self._server_sock = None
        self._clients = []
        self._accept_thread = None
        self._send_thread = None

    @property
    def active_profile(self) -> dict:
        return self.profiles[self.active_profile_name]

    def set_profile(self, profile_name: str):
        if profile_name not in self.profiles:
            raise ValueError(f"未知图传档位: {profile_name}")
        with self._lock:
            self.active_profile_name = profile_name
            self._consec_drops = 0
            self._consec_slow_sends = 0
            self._consec_fast_sends = 0
            if profile_name == "remote_std":
                self.auto_downgraded = False

    def _check_auto_downgrade_unlocked(self):
        """弱网自动降档保护：remote_std 连续丢帧 >=8 或连续慢发 >=3 次时自动切 remote_survival，绝不覆盖 qr_hd！"""
        if (
            self.auto_adapt
            and self.active_profile_name == "remote_std"
            and "remote_survival" in self.profiles
            and (self._consec_drops >= 8 or self._consec_slow_sends >= 3)
        ):
            self.active_profile_name = "remote_survival"
            self.auto_downgraded = True
            self._consec_drops = 0
            self._consec_slow_sends = 0

    def should_send_now(self, now_t: float = None) -> bool:
        now = time.monotonic() if now_t is None else float(now_t)
        fps = max(1, int(self.active_profile["fps"]))
        interval = 1.0 / fps
        if now - self._last_send_t >= interval:
            self._last_send_t = now
            return True
        return False

    def encode_latest_frame(self, frame):
        """将最新一帧按当前档位缩放并 JPEG 压缩；空图安全返回 None。"""
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None:
            return None
        prof = self.active_profile
        target_w, target_h = int(prof["width"]), int(prof["height"])
        h, w = frame.shape[:2]
        if w == target_w and h == target_h:
            resized = frame
        else:
            resized = cv2.resize(frame, (target_w, target_h))
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(prof["jpeg_quality"])])
        if not ok:
            return None
        payload = buf.tobytes()
        self.sent_frames += 1
        self.total_bytes += len(payload)
        return payload

    def push_frame(self, frame, now_t: float = None, force: bool = False):
        """
        将最新一帧编码并写入 maxlen=1 覆盖槽位，通知后台发送线程推流。
        若上一帧尚未发出即被新帧覆盖，记录 dropped_frames（丢旧保新，绝不积压延迟）。
        """
        if (not force) and (not self.should_send_now(now_t=now_t)):
            return None
        payload = self.encode_latest_frame(frame)
        if payload is None:
            return None
        with self._lock:
            if self._frame_ev.is_set() and self._latest_jpg is not None:
                self.dropped_frames += 1
                self._consec_drops += 1
                self._check_auto_downgrade_unlocked()
            else:
                self._consec_drops = 0
            self._latest_jpg = payload
            self._latest_seq += 1
        self._frame_ev.set()
        return payload

    def start(self):
        if self._server_sock is not None:
            return
        self._stop_ev.clear()
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.bind_ip, self.bind_port))
        srv.listen(4)
        srv.settimeout(0.2)
        self._server_sock = srv
        self.bound_port = int(srv.getsockname()[1])

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._send_thread = threading.Thread(target=self._send_loop, daemon=True)
        self._accept_thread.start()
        self._send_thread.start()

    def _accept_loop(self):
        while not self._stop_ev.is_set() and self._server_sock is not None:
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(0.35)
            except OSError:
                pass
            with self._lock:
                # 最多同时保留 4 个客户端，避免无人清理的死连接占用带宽
                if len(self._clients) >= 4:
                    old = self._clients.pop(0)
                    try:
                        old.close()
                    except OSError:
                        pass
                self._clients.append(conn)
            # 新客户端连入后若已有缓存帧，立即唤醒推一帧
            if self._latest_jpg is not None:
                self._frame_ev.set()

    def _send_loop(self):
        last_sent_seq = 0
        while not self._stop_ev.is_set():
            triggered = self._frame_ev.wait(timeout=0.2)
            if self._stop_ev.is_set():
                break
            if not triggered:
                continue
            self._frame_ev.clear()

            with self._lock:
                payload = self._latest_jpg
                seq = self._latest_seq
                clients = list(self._clients)

            if payload is None or not clients or seq == last_sent_seq:
                continue

            packet = struct.pack("!I", len(payload)) + payload
            dead = []
            sent_any = False
            max_send_dt = 0.0
            for conn in clients:
                t_s = time.monotonic()
                try:
                    conn.sendall(packet)
                    sent_any = True
                    max_send_dt = max(max_send_dt, time.monotonic() - t_s)
                except OSError:
                    dead.append(conn)

            with self._lock:
                if sent_any:
                    last_sent_seq = seq
                    self.tx_frames += 1
                    self._consec_drops = 0
                    if max_send_dt >= 0.18:
                        self._consec_slow_sends += 1
                        self._consec_fast_sends = 0
                        self._check_auto_downgrade_unlocked()
                    else:
                        self._consec_slow_sends = 0
                        self._consec_fast_sends += 1
                elif dead:
                    self._consec_slow_sends += 1
                    self._check_auto_downgrade_unlocked()

            if dead:
                with self._lock:
                    for conn in dead:
                        if conn in self._clients:
                            self._clients.remove(conn)
                        try:
                            conn.close()
                        except OSError:
                            pass

    def stop(self):
        self._stop_ev.set()
        self._frame_ev.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None
        with self._lock:
            for conn in self._clients:
                try:
                    conn.close()
                except OSError:
                    pass
            self._clients.clear()
        for t in (self._accept_thread, self._send_thread):
            if t is not None and t.is_alive():
                t.join(timeout=0.5)
        self._accept_thread = None
        self._send_thread = None

    def estimate_mbps(self, sample_kb: float) -> float:
        fps = float(self.active_profile["fps"])
        return sample_kb * fps * 8.0 / 1000.0
