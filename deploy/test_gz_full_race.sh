#!/usr/bin/env bash
# =====================================================================
# Modern Gazebo 10.7 全赛程 7 关端到端物理闭环自动验收脚本
# 使用独立 GZ_PARTITION + ROS_DOMAIN_ID，不干扰桌面已打开的 Gazebo 窗口！
# =====================================================================
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CFG="${1:-configs/config_gazebo_sunny.json}"
BLOCKED="${2:-LEFT}"
SUN_MODE="${3:-sunny}"
CONE_JITTER="${4:-0.0}"

set +u
source /opt/ros/lyrical/setup.bash
set -u

export GZ_PARTITION="gz_verify_2026"
export ROS_DOMAIN_ID=42
export GZ_SIM_RESOURCE_PATH="${PROJECT_ROOT}/sim/models:${GZ_SIM_RESOURCE_PATH:-}"
export LIBGL_ALWAYS_SOFTWARE=1

cd "${PROJECT_ROOT}"
python3 sim/build_gz_world.py --blocked-slot "${BLOCKED}" --track-color red --sun-mode "${SUN_MODE}" --cone-jitter "${CONE_JITTER}"

echo "=== [1/4] 启动无头 Modern Gazebo 10.7 官方 1-2-3-4 标准赛道 ==="
gz sim -r -s --headless-rendering "${PROJECT_ROOT}/sim/worlds/smartcar_track_2026.sdf" >/tmp/gz_full_sim.log 2>&1 &
P0=$!

sleep 3.0
echo "=== [2/4] 启动双摄、仿真时钟、真值位姿与传感桥接 ==="
ros2 run ros_gz_image image_bridge /camera/front/image_raw /camera/gimbal/image_raw >/tmp/gz_full_img.log 2>&1 &
P1=$!
ros2 run ros_gz_bridge parameter_bridge \
  /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
  /model/xt_netrc_2026/pose@geometry_msgs/msg/Pose[gz.msgs.Pose \
  /odom@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU \
  /cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
  /gimbal/yaw_rad@std_msgs/msg/Float64]gz.msgs.Double \
  /gimbal/pitch_rad@std_msgs/msg/Float64]gz.msgs.Double >/tmp/gz_full_param.log 2>&1 &
P2=$!

echo "=== [3/4] 启动 smartcar_2026 ROS 2 控车节点 (use_sim_time=true) ==="
python3 -u sim/ros2_bridge.py --cfg "${CFG}" --cam-qos reliable --ros-args -p use_sim_time:=true >/tmp/gz_full_bridge.log 2>&1 &
P3=$!

cleanup_verify() {
  for p in ${P3} ${P2} ${P1} ${P0}; do
    pkill -P "${p}" 2>/dev/null || true
    kill "${p}" 2>/dev/null || true
  done
}
trap cleanup_verify EXIT INT TERM

sleep 1.5
echo "=== [4/4] 启动 Gazebo 自动裁判验收（全 7 关直至 STAGE_6_FINISH, blocked=${BLOCKED}）==="
python3 -u sim/gz_referee.py --verify --red-sec 4.0 --blocked-slot "${BLOCKED}" --ros-args -p use_sim_time:=true
