#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS 2 (Lyrical / Humble) + Modern Gazebo (gz-sim) 3D 物理仿真与实车桥接节点（双轨路线之二）
将 smartcar_2026 的核心视觉/状态机/看门狗算法无缝桥接到标准 ROS 2 / XT-NetRC 话题：
  订阅：
    - /camera/front/image_raw   (sensor_msgs/Image, SENSOR_DATA best_effort QoS)
    - /camera/gimbal/image_raw  (sensor_msgs/Image, SENSOR_DATA best_effort QoS)
    - /odom                     (nav_msgs/Odometry -> 换算入库定距 cm)
    - /imu/data                 (sensor_msgs/Imu -> 四元数解算航向角 yaw_deg，打通停车区 Stanley/IMU 锁直)
  发布：
    - /cmd_vel                  (geometry_msgs/Twist -> 线速度与阿克曼转角，支持注入真实电调延迟/死区/压降)
    - /gimbal/cmd               (std_msgs/Float32MultiArray -> [yaw_deg, pitch_deg])
    - /smartcar/stage           (std_msgs/String -> 当前 FSM 阶段，供外部监控与自动裁判订阅)

用法：
  1) 无 ROS 2 环境离线契约自检：
     python3 sim/ros2_bridge.py --cfg configs/config_sunny.json --mock-check
  2) ROS 2 Lyrical + Modern Gazebo / ROS 2 仿真闭环运行：
     source /opt/ros/lyrical/setup.bash
     python3 sim/ros2_bridge.py --cfg configs/config_sunny.json --actuator-delay-ms 60 --barrel-k1 -0.18
"""

import argparse
from collections import deque
import json
import math
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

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
    "pub_stage": "/smartcar/stage",
}


def steer_deg_to_angular_z(speed_mps: float, steer_deg: float, wheelbase_m: float = 0.26) -> float:
    """阿克曼转向角转 ROS /cmd_vel angular.z（ROS 约定左转 +z，右转 -z）。"""
    if abs(speed_mps) < 1e-3:
        return 0.0
    # smartcar_2026 约定 steer_deg > 0 为右转 -> ROS angular.z 取负号
    return -(speed_mps / wheelbase_m) * math.tan(math.radians(steer_deg))


def quat_to_yaw_deg(x: float, y: float, z: float, w: float) -> float:
    """ROS 四元数 (x,y,z,w) 转航向角（度，对齐 smartcar_2026 右转为正约定）。"""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw_ros_deg = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return -yaw_ros_deg


class BarrelDistortionInjector:
    """
    OpenCV Brown-Conrady 径向桶形畸变注入器（<1ms）：
    规避 gz-sim Ogre2 离屏渲染下 <distortion> 已知失效/段错误缺陷，精准复现 120°/150° 镜头畸变。
    """

    def __init__(self, k1: float = 0.0):
        self.k1 = float(k1)
        self._cached_shape = None
        self._map1 = None
        self._map2 = None

    def apply(self, frame):
        if abs(self.k1) < 1e-5 or frame is None or cv2 is None or np is None:
            return frame
        h, w = frame.shape[:2]
        if self._cached_shape != (h, w):
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx, cy = w * 0.5, h * 0.5
            nx = (xx - cx) / max(1.0, cx)
            ny = (yy - cy) / max(1.0, cy)
            r2 = nx * nx + ny * ny
            scale = 1.0 + self.k1 * r2
            self._map1 = (nx * scale * cx + cx).astype(np.float32)
            self._map2 = (ny * scale * cy + cy).astype(np.float32)
            self._cached_shape = (h, w)
        return cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def run_mock_check(cfg: dict):
    """未安装 ROS 2 时离线核验桥接层转换公式、IMU 四元数解算与话题映射。"""
    chassis = ChassisDriver(cfg, sim_mode=True)
    gimbal = GimbalDriver(cfg, sim_mode=True)
    fsm = RacePipelineFSM(cfg)
    _ = StallWatchdog(max_auto_stop_sec=float(cfg["control"]["max_stop_watchdog_sec"]))

    clamped_steer = chassis.set_steer(18.0)
    ang_z = steer_deg_to_angular_z(1.0, clamped_steer)
    y_deg, p_deg = gimbal.pose_traffic_light()
    yaw_check = quat_to_yaw_deg(0.0, 0.0, math.sin(math.radians(15.0) / 2.0), math.cos(math.radians(15.0) / 2.0))
    assert abs(yaw_check - (-15.0)) < 0.05, f"IMU四元数解算异常: {yaw_check}"

    print("=" * 78)
    print("[ROS 2 / Modern Gazebo 桥接层离线自检]")
    print("  话题映射表:")
    for k, v in TOPIC_MAP.items():
        print(f"    {k:<16} -> {v}")
    print(f"  阿克曼换算: v=1.0m/s, steer=+{clamped_steer:.1f}°(右转) -> /cmd_vel angular.z={ang_z:+.3f} rad/s")
    print(f"  IMU 解算  : ROS +15°(左转) -> smartcar yaw={yaw_check:+.2f}°")
    print(f"  云台命令  : pose_traffic_light() -> /gimbal/cmd [{y_deg:.1f}, {p_deg:.1f}]")
    print(f"  状态机就绪: initial_stage={fsm.stage}, dirty_flags={fsm.audit_initial_flags()}")
    print("[PASS] ROS 2 桥接层契约自检通过！（支持 ROS 2 Lyrical/Humble 与 Modern Gazebo gz-sim）")
    print("=" * 78)


def run_ros2_node(cfg: dict, actuator_delay_ms: float = 0.0, voltage_scale: float = 1.0,
                  deadzone_mps: float = 0.0, barrel_k1: float = 0.0, start_auto: bool = True,
                  cam_qos_mode: str = "reliable"):
    try:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSPresetProfiles
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image, Imu
        from std_msgs.msg import Float32MultiArray, Float64, String
    except ImportError as exc:
        print(f"[提示] 当前环境未检测到 ROS 2 Python 依赖 ({exc})。")
        print("  1) 若要在纯 Python 仿真运行，请执行: python3 sim/sim_runner.py --mode full-auto")
        print("  2) 若要部署 ROS 2 + Modern Gazebo 3D 仿真，请执行: bash deploy/setup_ros2_gazebo_sim.sh")
        sys.exit(2)

    try:
        from cv_bridge import CvBridge
    except ImportError:
        CvBridge = None

    def _imgmsg_to_bgr(msg: Image, bridge_obj):
        if bridge_obj is not None:
            return bridge_obj.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        if np is None or cv2 is None:
            return None
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        enc = str(msg.encoding).lower()
        if enc in ("bgr8", "rgb8"):
            img = arr.reshape((int(msg.height), int(msg.width), 3))
            return img[:, :, ::-1].copy() if enc == "rgb8" else img.copy()
        return None

    class SmartCarRos2Bridge(Node):
        def __init__(self):
            super().__init__("smartcar_2026_bridge")
            self.bridge = CvBridge() if CvBridge is not None else None
            self.chassis = ChassisDriver(cfg, sim_mode=True)
            self.gimbal = GimbalDriver(cfg, sim_mode=True)
            self.fsm = RacePipelineFSM(cfg)
            if start_auto:
                self.fsm.switch_remote_to_auto()  # Gazebo/ROS2 自主仿真默认从 STAGE_1_LAUNCH 起步
            self.stall_wd = StallWatchdog(max_auto_stop_sec=float(cfg["control"]["max_stop_watchdog_sec"]))
            self.distorter = BarrelDistortionInjector(k1=barrel_k1)

            self.actuator_delay_sec = max(0.0, float(actuator_delay_ms) / 1000.0)
            self.voltage_scale = max(0.75, min(1.25, float(voltage_scale)))
            self.deadzone_mps = max(0.0, float(deadzone_mps))
            self._cmd_queue = deque()  # (deliver_t, spd, steer)

            self.front_frame = None
            self.gimbal_frame = None
            self._front_ts = None
            self._gimbal_ts = None
            self._front_seq = 0
            self._gimbal_seq = 0
            self._last_front_seq = -1
            self._last_gimbal_seq = -1
            self._last_auto_t = None
            self._stale_timeout = float(cfg.get("camera", {}).get("stale_timeout_sec", 0.35))
            self._odom_origin = None
            self.trip_cm = 0.0
            self.yaw_deg = None

            cam_qos = QoSPresetProfiles.SENSOR_DATA.value if cam_qos_mode == "sensor_data" else 1
            self.create_subscription(Image, TOPIC_MAP["sub_cam_front"], self._on_front_img, cam_qos)
            self.create_subscription(Image, TOPIC_MAP["sub_cam_gimbal"], self._on_gimbal_img, cam_qos)
            self.create_subscription(Odometry, TOPIC_MAP["sub_odom"], self._on_odom, 10)
            self.create_subscription(Imu, TOPIC_MAP["sub_imu"], self._on_imu, 10)
            self.pub_cmd = self.create_publisher(Twist, TOPIC_MAP["pub_cmd_vel"], 10)
            self.pub_gimbal = self.create_publisher(Float32MultiArray, TOPIC_MAP["pub_gimbal"], 10)
            self.pub_gimbal_yaw = self.create_publisher(Float64, "/gimbal/yaw_rad", 10)
            self.pub_gimbal_pitch = self.create_publisher(Float64, "/gimbal/pitch_rad", 10)
            self.pub_stage = self.create_publisher(String, TOPIC_MAP["pub_stage"], 10)

            self._init_gimbal_resets = 6
            self.create_timer(0.05, self._on_tick)  # 20Hz 控制周期（启用 use_sim_time 时自动锁定仿真时钟）
            # 启动即复位云台至水平前视并下发零速，避免同窗口二次切换档位时沿用上一轮的扫码偏角或残余车速
            self.pub_cmd.publish(Twist())
            self._publish_gimbal(*self.gimbal.pose_drive())
            self.get_logger().info(
                f"smartcar_2026 ROS 2 桥接节点已启动 | delay={actuator_delay_ms:.0f}ms | v_scale={self.voltage_scale:.2f} | k1={barrel_k1:.2f}"
            )

        def _now_sec(self) -> float:
            return self.get_clock().now().nanoseconds * 1e-9

        def _on_front_img(self, msg: Image):
            img = _imgmsg_to_bgr(msg, self.bridge)
            if img is not None:
                self.front_frame = self.distorter.apply(img)
                self._front_ts = self._now_sec()
                self._front_seq += 1

        def _on_gimbal_img(self, msg: Image):
            img = _imgmsg_to_bgr(msg, self.bridge)
            if img is not None:
                self.gimbal_frame = img
                self._gimbal_ts = self._now_sec()
                self._gimbal_seq += 1

        def _on_odom(self, msg: Odometry):
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            if self._odom_origin is None:
                self._odom_origin = (x, y)
            self.trip_cm = math.hypot(x - self._odom_origin[0], y - self._odom_origin[1]) * 100.0

        def _on_imu(self, msg: Imu):
            q = msg.orientation
            self.yaw_deg = quat_to_yaw_deg(q.x, q.y, q.z, q.w)

        def _apply_actuator_physics(self, spd: float, steer: float, now: float):
            if self.actuator_delay_sec > 1e-4:
                self._cmd_queue.append((now + self.actuator_delay_sec, spd, steer))
                out_spd, out_steer = 0.0, 0.0
                while self._cmd_queue and self._cmd_queue[0][0] <= now:
                    _, out_spd, out_steer = self._cmd_queue.popleft()
                spd, steer = out_spd, out_steer
            if abs(spd) < self.deadzone_mps:
                spd = 0.0
            else:
                spd = spd * self.voltage_scale
            return spd, steer

        def _on_tick(self):
            now = self._now_sec()
            if now <= 0.0:
                return
            if self._init_gimbal_resets > 0 and self.fsm.stage == "STAGE_1_LAUNCH":
                self._publish_gimbal(*self.gimbal.pose_drive())
                self._init_gimbal_resets -= 1
            if self._front_ts is not None and self._front_ts <= 0.0:
                self._front_ts = now
            if self._gimbal_ts is not None and self._gimbal_ts <= 0.0:
                self._gimbal_ts = now
            if self.front_frame is None or self._front_ts is None or (now - self._front_ts) > self._stale_timeout:
                self.chassis.emergency_stop()
                self.pub_cmd.publish(Twist())
                return

            gimbal_valid = (
                self.gimbal_frame is not None
                and self._gimbal_ts is not None
                and (now - self._gimbal_ts) <= self._stale_timeout
            )
            eff_gimbal = self.gimbal_frame if gimbal_valid else None

            has_new_frame = (self._front_seq != self._last_front_seq) or (
                self.fsm.stage == "STAGE_3_TRAFFIC" and self._gimbal_seq != self._last_gimbal_seq
            )
            need_timer_tick = (self.fsm.stage == "STAGE_2_ZEBRA" and self.fsm.zebra_stopping) or (
                self.fsm.stage == "STAGE_6_FINISH"
            )
            if not (has_new_frame or need_timer_tick):
                return

            dt_auto = (now - self._last_auto_t) if self._last_auto_t is not None else 0.05
            act = self.fsm.step_auto(
                self.front_frame,
                eff_gimbal,
                trip_distance_cm=self.trip_cm,
                now_t=now,
                dt=dt_auto,
                yaw_deg=self.yaw_deg,
            )
            self._last_auto_t = now
            self._last_front_seq = self._front_seq
            self._last_gimbal_seq = self._gimbal_seq

            if act["reset_encoder"]:
                self._odom_origin = None
                self.trip_cm = 0.0
            if act["gimbal_pose"] == "TRAFFIC_UP":
                self._publish_gimbal(*self.gimbal.pose_traffic_light())
            elif act["gimbal_pose"] == "DRIVE":
                self._publish_gimbal(*self.gimbal.pose_drive())
            if act["enter_finish_qr"]:
                self._publish_gimbal(*self.gimbal.pose_qr_scan(slot=act.get("qr_slot")))
            elif act.get("gimbal_delta") is not None:
                dy, dp = act["gimbal_delta"]
                self._publish_gimbal(*self.gimbal.nudge_angles(dy, dp))

            cmd_spd = act["speed"]
            if self.fsm.stage == "STAGE_3_TRAFFIC" and eff_gimbal is None and cmd_spd > 0.0:
                cmd_spd = min(cmd_spd, float(cfg["control"]["speed_slow"]))
            spd, steer = self.chassis.drive(cmd_spd, act["steer"])

            stall_act, _ = self.stall_wd.check(spd, self.fsm.stage, now_t=now)
            if stall_act == "FORCE_ESCAPE":
                esc_act = self.fsm.handle_stall_escape(now_t=now)
                if esc_act["gimbal_pose"] == "DRIVE":
                    self._publish_gimbal(*self.gimbal.pose_drive())
                elif esc_act["gimbal_pose"] == "TRAFFIC_UP":
                    self._publish_gimbal(*self.gimbal.pose_traffic_light())
                spd, steer = self.chassis.drive(esc_act["speed"], esc_act["steer"])
                self.stall_wd.reset()

            if act["event_log"]:
                self.get_logger().info(f"[{self.fsm.stage}] {act['event_log']}")
            if os.environ.get("SMARTCAR_DEBUG_S3") == "1" and self.fsm.stage == "STAGE_3_TRAFFIC":
                self.get_logger().info(
                    f"[S3] t={now:.2f} yaw={self.yaw_deg} lctr={self.fsm.lane.last_center:.1f} "
                    f"L={self.fsm.lane.last_left_x} R={self.fsm.lane.last_right_x} steer={steer:+.1f} spd={spd:.2f}"
                )
            if os.environ.get("SMARTCAR_DEBUG_S5") == "1" and self.fsm.stage == "STAGE_5_PARKING":
                self.get_logger().info(
                    f"[S5] yaw={self.yaw_deg} tyaw={self.fsm.track_heading_yaw_deg} "
                    f"lctr={self.fsm.lane.last_center:.1f} L={self.fsm.lane.last_left_x} R={self.fsm.lane.last_right_x} "
                    f"slot={self.fsm.parking_target_slot} dep={self.fsm.parking_depth_started} steer={steer:+.1f}"
                )

            eff_spd, eff_steer = self._apply_actuator_physics(spd, steer, now)
            tw = Twist()
            tw.linear.x = float(eff_spd)
            tw.angular.z = float(steer_deg_to_angular_z(eff_spd, eff_steer))
            self.pub_cmd.publish(tw)

            st_msg = String()
            st_msg.data = self.fsm.stage
            self.pub_stage.publish(st_msg)

        def _publish_gimbal(self, yaw_deg: float, pitch_deg: float):
            m = Float32MultiArray()
            m.data = [float(yaw_deg), float(pitch_deg)]
            self.pub_gimbal.publish(m)
            # 同步驱动 Modern Gazebo 2-DOF 云台伺服关节 (弧度制)
            my = Float64()
            my.data = math.radians(float(yaw_deg))
            mp = Float64()
            mp.data = math.radians(float(pitch_deg))
            self.pub_gimbal_yaw.publish(my)
            self.pub_gimbal_pitch.publish(mp)

    rclpy.init(args=sys.argv)
    node = SmartCarRos2Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 ROS 2 / Modern Gazebo 桥接节点")
    parser.add_argument("--cfg", default="configs/config_sunny.json")
    parser.add_argument("--mock-check", action="store_true", help="无 ROS 2 环境执行话题与换算自检")
    parser.add_argument("--actuator-delay-ms", type=float, default=0.0, help="仿真注入电调/舵机执行器延迟 (ms)")
    parser.add_argument("--voltage-scale", type=float, default=1.0, help="仿真注入电池压降速度增益系数 (如 0.90~1.10)")
    parser.add_argument("--deadzone-mps", type=float, default=0.0, help="仿真注入低速静摩擦死区 (m/s)")
    parser.add_argument("--barrel-k1", type=float, default=0.0, help="仿真注入广角桶形畸变系数 k1 (如 -0.18)")
    parser.add_argument("--cam-qos", choices=["reliable", "sensor_data"], default="reliable", help="图像订阅 QoS (默认 reliable depth=1)")
    args, _ = parser.parse_known_args()

    cfg_path = args.cfg if os.path.isabs(args.cfg) else os.path.join(PROJECT_ROOT, args.cfg)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if args.mock_check:
        run_mock_check(cfg)
    else:
        run_ros2_node(
            cfg,
            actuator_delay_ms=args.actuator_delay_ms,
            voltage_scale=args.voltage_scale,
            deadzone_mps=args.deadzone_mps,
            barrel_k1=args.barrel_k1,
            cam_qos_mode=args.cam_qos,
        )


if __name__ == "__main__":
    main()
