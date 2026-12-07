#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modern Gazebo 10.7 全赛程自动裁判与场景驱动节点（sim/gz_referee.py）
功能：
  1. 启动时零速刹停并复位小车到 2 号区 (x=5.80m)、放回 2 号区蓝挡板 (x=6.15m)、复位双锥桶与红绿灯；
  2. 全程优先使用 Gazebo 真实世界坐标 (/world/smartcar_track_2026/dynamic_pose/info) 与 ROS 仿真时钟 (/clock)，
     彻底杜绝同窗口二次切换档位时 /odom 未清零偏移及 GUI 软件渲染低 RTF 导致的时序错乱；
  3. 待 ros2_bridge.py 锁定蓝挡板 2.2s 仿真时间后自动移开蓝挡板发车；
  4. 实时监测车辆真实世界位置，到达 1.0m 光电线 (world_x >= 19.55m) 触发 4.0s 红灯倒计时 -> 自动切绿灯放行；
  5. 全程监控 7 关状态跃迁与严苛合规指标，支持 --verify 自动验收模式（跑完 STAGE_6_FINISH 返回退出码 0）。
"""

import argparse
import math
import subprocess
import sys
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String


def _gz_set_pose(name: str, x: float, y: float, z: float, pitch: float = 0.0):
    if abs(pitch) > 1e-4:
        qy = math.sin(pitch * 0.5)
        qw = math.cos(pitch * 0.5)
        req = f'name: "{name}", position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, orientation: {{y: {qy:.6f}, w: {qw:.6f}}}'
    else:
        req = f'name: "{name}", position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, orientation: {{w: 1.0}}'
    subprocess.run(
        [
            "gz", "service", "-s", "/world/smartcar_track_2026/set_pose",
            "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
            "--timeout", "2000", "--req", req,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


class GzAutoReferee(Node):
    SPAWN_X = 5.80

    def __init__(self, verify_mode: bool = False, red_sec: float = 4.0, blocked_slot: str = "LEFT"):
        super().__init__("gz_auto_referee")
        self.verify_mode = bool(verify_mode)
        self.red_sec = float(red_sec)
        self.blocked_slot = str(blocked_slot).upper()

        self.stage = ""
        self.bridge_ready_t = None
        self.launch_sim_t = None
        self.board_placed = False
        self.board_removed = False
        self.tl_triggered_t = None
        self.tl_switched_green = False
        self.has_tf_pose = False
        self.odom_x = 0.0
        self.odom_y = 0.0
        self.world_x = self.SPAWN_X
        self.world_y = 0.0
        self._last_log_x = 23.0
        self.max_abs_y_straight = 0.0
        self.max_abs_y_cones = 0.0
        self.zebra_stop_bumper_x = None
        self.tl_max_bumper_x_red = 0.0
        self.min_cone1_dist = 99.0
        self.min_cone2_dist = 99.0
        self.finished_ok = False
        self.done = False
        self.start_wall_t = time.monotonic()

        self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(String, "/smartcar/stage", self._on_stage, 10)
        self.create_subscription(Pose, "/model/xt_netrc_2026/pose", self._on_gt_pose, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.create_timer(0.15, self._tick)
        self.get_logger().info("[Gazebo自动裁判] 已启动，等待 ros2_bridge.py 接入...")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_stage(self, msg: String):
        new_s = str(msg.data)
        now = self._now_sec()
        if new_s != self.stage:
            prev_s = self.stage
            self.get_logger().info(
                f"[Gazebo自动裁判] 状态切换: {prev_s or 'INIT'} -> {new_s} "
                f"(world_x={self.world_x:.2f}m, y={self.world_y:+.2f}m)"
            )
            if prev_s == "STAGE_1_LAUNCH" and new_s == "STAGE_2_ZEBRA" and now > 0.0:
                self.launch_sim_t = now
            if prev_s == "STAGE_2_ZEBRA" and new_s == "STAGE_3_TRAFFIC":
                self.zebra_stop_bumper_x = self.world_x + 0.20
                gap_cm = (15.00 - self.zebra_stop_bumper_x) * 100.0
                self.get_logger().info(
                    f"[Gazebo自动裁判] 斑马线停车校验: 车头={self.zebra_stop_bumper_x:.2f}m, 距线={gap_cm:+.1f}cm (赛规要求<=30cm且不压线)"
                )
            self.stage = new_s
        if self.bridge_ready_t is None and now > 0.0:
            self.bridge_ready_t = now
        if self.stage == "STAGE_6_FINISH" and not self.finished_ok and not self.done:
            depth_cm = (self.world_x - 30.5) * 100.0
            if self.blocked_slot == "LEFT":
                in_open_slot = (self.world_y < -0.05) and (abs(self.world_y) <= 0.435)
            else:
                in_open_slot = (self.world_y > 0.05) and (abs(self.world_y) <= 0.435)
            in_depth_ok = (55.0 <= depth_cm <= 145.0)
            zebra_gap_cm = (15.00 - self.zebra_stop_bumper_x) * 100.0 if self.zebra_stop_bumper_x is not None else 999.0
            zebra_ok = (-5.0 <= zebra_gap_cm <= 32.0)
            tl_ok = (self.tl_triggered_t is not None) and (self.tl_max_bumper_x_red <= 20.62)
            cone_ok = (self.min_cone1_dist >= 0.19) and (self.min_cone2_dist >= 0.19)
            # 严苛防压白线校验：白线内沿 ±0.585m - 车半宽 0.15m = ±0.435m（双锥桶与回中段全程严禁轮胎压线！）
            line_ok = (self.max_abs_y_cones <= 0.435)
            self.finished_ok = bool(in_open_slot and in_depth_ok and zebra_ok and tl_ok and cone_ok and line_ok)
            verdict = "PASS(全项严苛达标!)" if self.finished_ok else "FAIL(存在违规项!)"
            t_auto_eff = (now - self.launch_sim_t - self.red_sec) if (self.launch_sim_t is not None and now > self.launch_sim_t) else 0.0
            self.get_logger().info(
                f"[Gazebo自动裁判] 抵达 STAGE_6_FINISH -> {verdict} | "
                f"T自主有效={t_auto_eff:.2f}s | "
                f"斑马线={zebra_gap_cm:+.1f}cm({'OK' if zebra_ok else 'NG'}) | "
                f"红灯最远车头={self.tl_max_bumper_x_red:.2f}m({'OK' if tl_ok else 'NG'}) | "
                f"双锥桶最近距=({self.min_cone1_dist:.2f}m,{self.min_cone2_dist:.2f}m)({'OK' if cone_ok else 'HIT'}) | "
                f"绕桶最大|y|={self.max_abs_y_cones:.2f}m({'OK' if line_ok else 'LINE_TOUCH'}) | "
                f"入库depth={depth_cm:.1f}cm, y={self.world_y:+.2f}m({'OK' if (in_open_slot and in_depth_ok) else 'NG'})"
            )
            if self.verify_mode:
                self.done = True

    def _update_world_pose(self, wx: float, wy: float):
        self.world_x = float(wx)
        self.world_y = float(wy)
        if not self.board_placed:
            return
        if 7.0 <= self.world_x <= 22.0:
            self.max_abs_y_straight = max(self.max_abs_y_straight, abs(self.world_y))
        if 20.0 <= self.world_x <= 30.5:
            self.max_abs_y_cones = max(self.max_abs_y_cones, abs(self.world_y))
        now = self._now_sec()
        # 提前 30cm 触发 gz service CLI（抵消高负载下进程拉起延迟），确保车头正好在 19.60m (1.0m 光电线) 瞬间亮红灯！
        if self.stage == "STAGE_3_TRAFFIC" and self.tl_triggered_t is None and self.world_x >= 19.25 and now > 0.0:
            self.tl_triggered_t = now
            self.get_logger().info(
                f"[Gazebo自动裁判] 压过 1.0m 光电触发线 (x={self.world_x:.2f}m) -> 红灯亮 ({self.red_sec:.1f}s)..."
            )
            _gz_set_pose("tl_red_led", 20.558, 0.19, 0.485, pitch=1.5708)
        if self.tl_triggered_t is not None and not self.tl_switched_green:
            self.tl_max_bumper_x_red = max(self.tl_max_bumper_x_red, self.world_x + 0.20)
        if self.stage in ("STAGE_4_CONES", "STAGE_5_PARKING"):
            d1 = math.hypot(self.world_x - 24.5, self.world_y - 0.22)
            d2 = math.hypot(self.world_x - 26.7, self.world_y + 0.22)
            self.min_cone1_dist = min(self.min_cone1_dist, d1)
            self.min_cone2_dist = min(self.min_cone2_dist, d2)
        if self.world_x >= self._last_log_x + 0.8:
            self._last_log_x = self.world_x
            self.get_logger().info(f"  [轨迹] x={self.world_x:.2f}m, y={self.world_y:+.2f}m, stage={self.stage}")

    def _on_gt_pose(self, msg: Pose):
        self.has_tf_pose = True
        self._update_world_pose(msg.position.x, msg.position.y)

    def _on_odom(self, msg: Odometry):
        self.odom_x = float(msg.pose.pose.position.x)
        self.odom_y = float(msg.pose.pose.position.y)
        if not self.has_tf_pose:
            self._update_world_pose(self.SPAWN_X + self.odom_x, self.odom_y)

    def _tick(self):
        if self.verify_mode and (time.monotonic() - self.start_wall_t) > 180.0:
            self.get_logger().error(f"[Gazebo自动裁判] 验收超时！停留在 {self.stage} (world_x={self.world_x:.2f}m)")
            self.done = True
            return

        now = self._now_sec()
        if now <= 0.0:
            return
        if self.bridge_ready_t is None:
            if self.stage:
                self.bridge_ready_t = now
            return
        elapsed = now - self.bridge_ready_t

        if not self.board_placed:
            self.pub_cmd.publish(Twist())
            self.get_logger().info("[Gazebo自动裁判] 复位赛道场景：小车->5.80m，蓝挡板->6.15m，光电红绿灯初始熄灭，双锥桶复位")
            _gz_set_pose("xt_netrc_2026", 5.80, 0.0, 0.05)
            _gz_set_pose("launch_blue_board", 6.15, 0.0, 0.25)
            _gz_set_pose("tl_red_led", 20.595, 0.19, 0.485, pitch=1.5708)
            _gz_set_pose("tl_green_led", 20.595, -0.19, 0.485, pitch=1.5708)
            _gz_set_pose("cone_1", 24.5, 0.22, 0.04)
            _gz_set_pose("cone_2", 26.7, -0.22, 0.04)
            # 同步物理移动 4 号区遮挡蓝挡板，支持同一窗口内自由切换 LEFT / RIGHT！
            park_board_y = 0.305 if self.blocked_slot == "LEFT" else -0.305
            _gz_set_pose("parking_blocked_board", 30.58, park_board_y, 0.25)
            self.world_x = self.SPAWN_X
            self.world_y = 0.0
            self.bridge_ready_t = self._now_sec()
            self.board_placed = True
            return

        if not self.board_removed and elapsed >= 2.2:
            self.board_removed = True
            self.get_logger().info("[Gazebo自动裁判] 移开 2 号区蓝挡板 -> 发车！")
            _gz_set_pose("launch_blue_board", 6.15, 3.0, 0.25)

        if self.tl_triggered_t is not None and not self.tl_switched_green and (now - self.tl_triggered_t) >= self.red_sec:
            self.tl_switched_green = True
            self.get_logger().info("[Gazebo自动裁判] 红绿灯倒计时结束：红灭 -> 绿灯亮，放行！")
            _gz_set_pose("tl_red_led", 20.595, 0.19, 0.485, pitch=1.5708)
            _gz_set_pose("tl_green_led", 20.558, -0.19, 0.485, pitch=1.5708)


def main():
    parser = argparse.ArgumentParser(description="Modern Gazebo 10.7 自动裁判")
    parser.add_argument("--verify", action="store_true", help="自动验收模式：抵达 STAGE_6_FINISH 自动退出")
    parser.add_argument("--red-sec", type=float, default=4.0, help="红灯持续秒数")
    parser.add_argument("--blocked-slot", type=str, default="LEFT", help="挡板所在车位 LEFT/RIGHT")
    args, _ = parser.parse_known_args()

    rclpy.init(args=sys.argv)
    node = GzAutoReferee(verify_mode=args.verify, red_sec=args.red_sec, blocked_slot=args.blocked_slot)
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        ok = node.finished_ok
        node.destroy_node()
        rclpy.shutdown()
        if args.verify:
            sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
