"""5G 通信与防核弹罚时模块：20Hz UDP 两级看门狗 + TCP 硬锁切换 + 三档低延迟图传。"""

from .udp_watchdog import UdpRemoteReceiver
from .tcp_switch import TcpAutoSwitchServer
from .video_stream import AdaptiveVideoStreamer, recv_frame

__all__ = ["UdpRemoteReceiver", "TcpAutoSwitchServer", "AdaptiveVideoStreamer", "recv_frame"]
