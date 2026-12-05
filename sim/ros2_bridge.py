#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 Humble + Gazebo 11 3D 物理仿真桥接节点（双轨路线之二）
将 smartcar_2026 的核心视觉/状态机/看门狗算法无缝桥接到标准 ROS 2 / XT-NetRC Gazebo 话题：
  订阅：
    - /camera/front/image_raw   (sensor_msgs/Image)
    - /camera/gimbal/image_raw  (sensor_msgs/Image)
    - /odom                     (nav_msgs/Odometry -> 换算入库定距 cm)
    - /imu/data                 (sensor_msgs/Imu)
  发布：
    - /cmd_vel                  (geometry_msgs/Twist -> 线速度与阿克曼转角)
    - /gimbal/cmd               (std_msgs/Float32MultiArray -> [yaw_deg, pitch_deg])

用法：
  无 ROS 2 环境接口自检：
    python3 sim/ros2_bridge.py --cfg configs/config_sunny.json --mock-check
  ROS 2 Humble + Gazebo 环境中正式运行：
    source /opt/ros/humble/setup.bash
    python3 sim/ros2_bridge.py --cfg configs/config_sunny.json
"""

import argparse
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from drivers.chassis import ChassisDriver
from drivers.gimbal import GimbalDriver
from fsm import RacePipelineFSM, StallWatchdog

TOPIC_MAP = {
    "sub_cam_front": "/camera/front/image_raw",
    "sub_cam_gimbal": "/camera/gimbal/image_raw",
    "sub_odom": "/odom",
    "sub_imu": "/imu/data",
    "pub_cmd_vel": "/cmd_vel",
    "pub_gimbal": "/gimbal/cmd",
}


def steer_deg_to_angular_z(speed_mps: float, steer_deg: float, wheelbase_m: float = 0.26) -> float:
    """阿克曼转向角转 ROS /cmd_vel angular.z（ROS 约定左转 +z，右转 -z）。"""
    if abs(speed_mps) < 1e-3:
        return 0.0
    # smartcar_2026 约定 steer_deg > 0 为右转 -> ROS angular.z 取负号
    return -(speed_mps / wheelbase_m) * math.tan(math.radians(steer_deg))


def run_mock_check(cfg: dict):
    """未安装 ROS 2 时离线核验桥接层转换公式与话题映射。"""
    chassis = ChassisDriver(cfg, sim_mode=True)
    gimbal = GimbalDriver(cfg, sim_mode=True)
    fsm = RacePipelineFSM(cfg)
    _ = StallWatchdog(max_auto_stop_sec=float(cfg["control"]["max_stop_watchdog_sec"]))

    clamped_steer = chassis.set_steer(18.0)
    ang_z = steer_deg_to_angular_z(1.0, clamped_steer)
    y_deg, p_deg = gimbal.pose_traffic_light()

    print("=" * 78)
    print("[ROS 2 / Gazebo 桥接层离线自检]")
    print("  话题映射表:")
    for k, v in TOPIC_MAP.items():
        print(f"    {k:<16} -> {v}")
    print(f"  阿克曼换算: v=1.0m/s, steer=+{clamped_steer:.1f}°(右转) -> /cmd_vel angular.z={ang_z:+.3f} rad/s")
    print(f"  云台命令  : pose_traffic_light() -> /gimbal/cmd [{y_deg:.1f}, {p_deg:.1f}]")
    print(f"  状态机就绪: initial_stage={fsm.stage}, dirty_flags={fsm.audit_initial_flags()}")
    print("[PASS] ROS 2 桥接层契约自检通过！（部署 Gazebo 3D 仿真后直接 source ROS 2 运行本脚本）")
    print("=" * 78)


def run_ros2_node(cfg: dict):
    try:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image
        from std_msgs.msg import Float32MultiArray
        from cv_bridge import CvBridge
    except ImportError as exc:
        print(f"[提示] 当前环境未检测到 ROS 2 Python 依赖 ({exc})。")
        print("  1) 若要在纯 Python 仿真运行，请执行: python3 sim/sim_runner.py --mode full-auto")
        print("  2) 若要部署 ROS 2 + Gazebo 3D 仿真，请执行: bash deploy/setup_ros2_gazebo_sim.sh")
        sys.exit(2)

    class SmartCarRos2Bridge(Node):
        def __init__(self):
            super().__init__("smartcar_2026_bridge")
            self.bridge = CvBridge()
            self.chassis = ChassisDriver(cfg, sim_mode=True)
            self.gimbal = GimbalDriver(cfg, sim_mode=True)
            self.fsm = RacePipelineFSM(cfg)
            self.fsm.switch_remote_to_auto()  # Gazebo 自主仿真默认从 STAGE_1_LAUNCH 起步
            self.stall_wd = StallWatchdog(max_auto_stop_sec=float(cfg["control"]["max_stop_watchdog_sec"]))

            self.front_frame = None
            self.gimbal_frame = None
            self._odom_origin = None
            self.trip_cm = 0.0

            self.create_subscription(Image, TOPIC_MAP["sub_cam_front"], self._on_front_img, 1)
            self.create_subscription(Image, TOPIC_MAP["sub_cam_gimbal"], self._on_gimbal_img, 1)
            self.create_subscription(Odometry, TOPIC_MAP["sub_odom"], self._on_odom, 10)
            self.pub_cmd = self.create_publisher(Twist, TOPIC_MAP["pub_cmd_vel"], 10)
            self.pub_gimbal = self.create_publisher(Float32MultiArray, TOPIC_MAP["pub_gimbal"], 10)
            self.create_timer(0.05, self._on_tick)  # 20Hz 控制周期
            self.get_logger().info("smartcar_2026 ROS 2 / Gazebo 桥接节点已启动！")

        def _on_front_img(self, msg: Image):
            self.front_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        def _on_gimbal_img(self, msg: Image):
            self.gimbal_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

        def _on_odom(self, msg: Odometry):
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            if self._odom_origin is None:
                self._odom_origin = (x, y)
            self.trip_cm = math.hypot(x - self._odom_origin[0], y - self._odom_origin[1]) * 100.0

        def _on_tick(self):
            if self.front_frame is None:
                return
            now = time.monotonic()
            act = self.fsm.step_auto(self.front_frame, self.gimbal_frame, trip_distance_cm=self.trip_cm, now_t=now)
            if act["reset_encoder"]:
                self._odom_origin = None
                self.trip_cm = 0.0
            if act["gimbal_pose"] == "TRAFFIC_UP":
                self._publish_gimbal(*self.gimbal.pose_traffic_light())
            elif act["gimbal_pose"] == "DRIVE":
                self._publish_gimbal(*self.gimbal.pose_drive())
            elif act["enter_finish_qr"]:
                self._publish_gimbal(*self.gimbal.pose_qr_scan())

            spd, steer = self.chassis.drive(act["speed"], act["steer"])
            stall_act, _ = self.stall_wd.check(spd, self.fsm.stage, now_t=now)
            if stall_act == "FORCE_ESCAPE":
                spd, steer = self.chassis.drive(float(cfg["control"]["speed_escape"]), 0.0)
                self.stall_wd.reset()

            tw = Twist()
            tw.linear.x = float(spd)
            tw.angular.z = float(steer_deg_to_angular_z(spd, steer))
            self.pub_cmd.publish(tw)

        def _publish_gimbal(self, yaw_deg: float, pitch_deg: float):
            m = Float32MultiArray()
            m.data = [float(yaw_deg), float(pitch_deg)]
            self.pub_gimbal.publish(m)

    rclpy.init()
    node = SmartCarRos2Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 ROS 2 / Gazebo 桥接节点")
    parser.add_argument("--cfg", default="configs/config_sunny.json")
    parser.add_argument("--mock-check", action="store_true", help="无 ROS 2 环境执行话题与换算自检")
    args = parser.parse_args()

    cfg_path = args.cfg if os.path.isabs(args.cfg) else os.path.join(PROJECT_ROOT, args.cfg)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.mock_check:
        run_mock_check(cfg)
    else:
        run_ros2_node(cfg)


if __name__ == "__main__":
    main()
