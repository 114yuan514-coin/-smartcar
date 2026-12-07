#!/usr/bin/env bash
# =====================================================================
# Modern Gazebo 10.7 交互式一键控车菜单（免重复输指令，支持单键重跑/连跑压测）
# 用法：bash ~/smartcar_2026/deploy/gz_menu.sh   （或直接运行 ~/gz）
# =====================================================================
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
BLOCKED="LEFT"
SUN_MODE="sunny"
CONE_JIT="0.0"
LAST_MODE="2"

set +u
source /opt/ros/lyrical/setup.bash
set -u

cleanup_children() {
  pkill -f "sim/ros2_bridge.py" 2>/dev/null || true
  pkill -f "sim/gz_referee.py" 2>/dev/null || true
  pkill -f "ros_gz_image.*image_bridge.*/camera/front/image_raw" 2>/dev/null || true
  pkill -f "ros_gz_bridge.*parameter_bridge.*/odom" 2>/dev/null || true
}
trap cleanup_children EXIT INT TERM

ensure_gz_running() {
  if ! pgrep -f "gz-sim-main" >/dev/null 2>&1; then
    echo ""
    echo "[提示] 未检测到正在运行的 Gazebo 窗口！"
    echo "你可以直接选菜单 [6] 一键启动/切换光照窗口，或在终端 1 运行："
    echo "  ~/gz_win ${BLOCKED} ${SUN_MODE} ${CONE_JIT}"
    echo ""
    return 1
  fi
  return 0
}

relaunch_gz_window() {
  cleanup_children
  pkill -f "[g]z sim" 2>/dev/null || true
  pkill -f "[g]z-sim" 2>/dev/null || true
  sleep 1.0
  cd "${PROJECT_ROOT}"
  python3 sim/build_gz_world.py --blocked-slot "${BLOCKED}" --track-color red --sun-mode "${SUN_MODE}" --cone-jitter "${CONE_JIT}"
  export DISPLAY="${DISPLAY:-:0}"
  export QT_QPA_PLATFORM=xcb
  export LIBGL_ALWAYS_SOFTWARE=1
  export GZ_SIM_RESOURCE_PATH="${PROJECT_ROOT}/sim/models:${GZ_SIM_RESOURCE_PATH:-}"
  nohup gz sim -r "${PROJECT_ROOT}/sim/worlds/smartcar_track_2026.sdf" >/tmp/gz_gui.log 2>&1 &
  echo ">>> 正在加载 Gazebo 3D 窗口 [光照=${SUN_MODE}, 遮挡位=${BLOCKED}, 锥桶偏移=${CONE_JIT}m] ..."
  for _ in $(seq 1 20); do
    if pgrep -f "gz-sim-main" >/dev/null 2>&1; then
      sleep 2.0
      echo ">>> Gazebo 3D 窗口已就绪！按 [2] 即可直接跑冲刺档观察 [${SUN_MODE}] 效果。"
      return 0
    fi
    sleep 0.5
  done
  echo "[告警] 未检测到 gz-sim-main 进程，请检查 /tmp/gz_gui.log 或在桌面终端 1 运行 ~/gz_win ${BLOCKED} ${SUN_MODE} ${CONE_JIT}"
}

run_single_race() {
  local cfg="$1"
  local label="$2"
  ensure_gz_running || return 1
  cleanup_children
  sleep 0.3

  cd "${PROJECT_ROOT}"
  echo "=================================================================="
  echo ">>> 启动 [${label}] | 配置=${cfg} | 遮挡位=${BLOCKED} (跑完自动回菜单，中途按 Ctrl+C 可中断)"
  echo "=================================================================="

  ros2 run ros_gz_image image_bridge /camera/front/image_raw /camera/gimbal/image_raw >/tmp/gz_demo_img.log 2>&1 &
  local p1=$!
  ros2 run ros_gz_bridge parameter_bridge \
    /clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock \
    /model/xt_netrc_2026/pose@geometry_msgs/msg/Pose[gz.msgs.Pose \
    /odom@nav_msgs/msg/Odometry[gz.msgs.Odometry \
    /imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU \
    /cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
    /gimbal/yaw_rad@std_msgs/msg/Float64]gz.msgs.Double \
    /gimbal/pitch_rad@std_msgs/msg/Float64]gz.msgs.Double >/tmp/gz_demo_param.log 2>&1 &
  local p2=$!
  python3 -u sim/ros2_bridge.py --cfg "${cfg}" --cam-qos reliable --ros-args -p use_sim_time:=true >/tmp/gz_demo_bridge.log 2>&1 &
  local p3=$!

  sleep 1.5
  set +e
  python3 -u sim/gz_referee.py --verify --red-sec 4.0 --blocked-slot "${BLOCKED}" --ros-args -p use_sim_time:=true
  local rc=$?
  set -e

  for p in $p3 $p2 $p1; do
    pkill -P "$p" 2>/dev/null || true
    kill "$p" 2>/dev/null || true
  done
  cleanup_children
  return "${rc}"
}

while true; do
  echo ""
  echo "==================== smartcar_2026 Gazebo 一键控制台 ===================="
  echo "  当前 3D 窗口: 遮挡位=[${BLOCKED}] | 光照=[${SUN_MODE}] | 偏移=[${CONE_JIT}m]   (回车重复 [${LAST_MODE}])"
  echo "  [1] 跑一轮 保底档 (2.65 m/s)"
  echo "  [2] 跑一轮 冲刺档 (<23.5s)"
  echo "  [3] 连续自动连跑 3 轮冲刺档（统计通过率）"
  echo "  [4] 实时切换 4 号区蓝挡板 (LEFT <-> RIGHT)"
  echo "  [5] 跑 Gazebo 6 场多变量复杂环境矩阵 (无头全自动)"
  echo "  [6] 切换 3D 窗口光照与偏移 (晴天 / 强逆光 / 阴天 / 夕阳)"
  echo "  [q] 退出"
  echo "========================================================================="
  read -r -p "请选择 [1/2/3/4/5/6/q，回车默认 ${LAST_MODE}]: " choice || break
  choice="${choice:-$LAST_MODE}"

  case "${choice}" in
    1)
      LAST_MODE="1"
      run_single_race "configs/config_gazebo_sunny.json" "保底档" || true
      ;;
    2)
      LAST_MODE="2"
      run_single_race "configs/config_gazebo_sprint_sunny.json" "冲刺档" || true
      ;;
    3)
      LAST_MODE="3"
      pass_cnt=0
      for i in 1 2 3; do
        echo ">>> [连跑压测 ${i}/3]"
        if run_single_race "configs/config_gazebo_sprint_sunny.json" "冲刺档 #${i}/3"; then
          pass_cnt=$((pass_cnt + 1))
        fi
        sleep 1.0
      done
      echo ">>> 冲刺档 3 连跑完成：${pass_cnt}/3 PASS！"
      ;;
    4)
      if [ "${BLOCKED}" = "LEFT" ]; then
        BLOCKED="RIGHT"
        pby="-0.305"
      else
        BLOCKED="LEFT"
        pby="0.305"
      fi
      gz service -s /world/smartcar_track_2026/set_pose \
        --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 2000 \
        --req "name: \"parking_blocked_board\", position: {x: 30.58, y: ${pby}, z: 0.25}, orientation: {w: 1.0}" >/dev/null 2>&1 || true
      echo ">>> 已立即将 4 号区 3D 蓝挡板移动至 [${BLOCKED}] 位！"
      ;;
    5)
      LAST_MODE="5"
      cd "${PROJECT_ROOT}" && bash deploy/test_gz_env_matrix.sh || true
      ;;
    6)
      echo ""
      echo "  选择 3D 窗口光照模式："
      echo "    1) sunny  - 正午晴天硬树影"
      echo "    2) glare  - 斜逆光强反光"
      echo "    3) cloudy - 阴天低照度"
      echo "    4) sunset - 夕阳斜射长阴影"
      read -r -p "  光照 [1/2/3/4，默认 2=glare]: " s_ch || true
      case "${s_ch:-2}" in
        1) SUN_MODE="sunny" ;;
        2) SUN_MODE="glare" ;;
        3) SUN_MODE="cloudy" ;;
        4) SUN_MODE="sunset" ;;
        *) echo "  保留原光照: ${SUN_MODE}" ;;
      esac
      read -r -p "  是否开启锥桶位置偏移 0.04m？[y/N]: " j_ch || true
      case "${j_ch:-n}" in
        y|Y) CONE_JIT="0.04" ;;
        *) CONE_JIT="0.0" ;;
      esac
      relaunch_gz_window || true
      ;;
    q|Q)
      echo ">>> 已退出并清理全部桥接进程。"
      break
      ;;
    *)
      echo "无效选项: ${choice}"
      ;;
  esac
done
