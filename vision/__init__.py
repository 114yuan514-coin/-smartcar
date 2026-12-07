"""视觉检测模块包（全部参数由 JSON 驱动，均含空图保护与连续帧防抖）。"""

from .blue_board import BlueBoardLauncher
from .lane_tracker import LaneTrackerPD
from .zebra import ZebraCrossingDetector
from .traffic_light import TrafficLightDetector
from .cones import ConeDetector
from .parking import ParkingZoneDetector
from .npu_fallback import NpuHsvDualInsurance
from .npu_detector import AsyncNpuDetector
from .qr_align import QrGimbalAligner

__all__ = [
    "BlueBoardLauncher",
    "LaneTrackerPD",
    "ZebraCrossingDetector",
    "TrafficLightDetector",
    "ConeDetector",
    "ParkingZoneDetector",
    "NpuHsvDualInsurance",
    "AsyncNpuDetector",
    "QrGimbalAligner",
]
