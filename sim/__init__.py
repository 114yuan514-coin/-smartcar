"""smartcar_2026 双轨仿真套件：纯 Python+OpenCV 闭环仿真 + ROS 2/Gazebo 话题桥接。"""

from .world import AckermannCar, AutoReferee, RaceWorld
from .camera_renderer import SyntheticCameraRenderer

__all__ = ["AckermannCar", "AutoReferee", "RaceWorld", "SyntheticCameraRenderer"]
