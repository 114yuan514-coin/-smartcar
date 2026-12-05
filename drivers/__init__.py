"""硬件抽象层（HAL）：支持离线/虚拟机 sim 后端与实车 real 后端无缝切换。"""

from .camera import DualCameraManager
from .chassis import ChassisDriver
from .sensors import ImuEncoderSensors
from .gimbal import GimbalDriver
from .audio import VoicePlayer

__all__ = [
    "DualCameraManager",
    "ChassisDriver",
    "ImuEncoderSensors",
    "GimbalDriver",
    "VoicePlayer",
]
