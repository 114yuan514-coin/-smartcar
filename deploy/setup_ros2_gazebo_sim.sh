#!/usr/bin/env bash
# =====================================================================
# 双轨仿真 · 路线二：Ubuntu ROS 2 (Lyrical / Humble) + Modern Gazebo (gz-sim) 环境体检与安装脚本
# 自动适配：
#   - Ubuntu 26.04 (resolute) -> ROS 2 Lyrical + ros-lyrical-ros-gz (Modern Gazebo gz-sim)
#   - Ubuntu 22.04 (jammy)    -> ROS 2 Humble  + ros-humble-gazebo-ros-pkgs
# 默认 --check 只体检不改动系统；确认安装请执行 sudo bash deploy/setup_ros2_gazebo_sim.sh --install
# =====================================================================
set -euo pipefail

MODE="${1:---check}"
UBUNTU_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-unknown}")"
echo "=== [ROS 2 + Gazebo 3D 物理仿真环境体检] Ubuntu=${UBUNTU_CODENAME} | 模式=${MODE} ==="

ROS_DISTRO_FOUND=""
for d in lyrical jazzy humble; do
  if [ -f "/opt/ros/${d}/setup.bash" ]; then
    ROS_DISTRO_FOUND="${d}"
    echo "  [OK] 已检测到 ROS 2 ${d}: /opt/ros/${d}"
    break
  fi
done
if [ -z "${ROS_DISTRO_FOUND}" ]; then
  echo "  [未安装] 当前未检测到 /opt/ros/*"
fi

if command -v gz >/dev/null 2>&1; then
  echo "  [OK] 已检测到 Modern Gazebo (gz): $(gz sim --version 2>/dev/null | head -n 1 || which gz)"
elif command -v gazebo >/dev/null 2>&1; then
  echo "  [OK] 已检测到 Gazebo Classic: $(gazebo --version | head -n 1)"
else
  echo "  [未安装] 当前未检测到 gz / gazebo 物理引擎"
fi

if [ "${MODE}" != "--install" ]; then
  echo ""
  echo "【下一步操作指引】"
  echo "  1) 安装完成后启动 Modern Gazebo 10.7 + ROS 2 物理闭环："
  echo "       终端 1：bash deploy/gz_win.sh"
  echo "       终端 2：bash deploy/gz_menu.sh"
  echo "  2) 安装 Modern Gazebo (gz-sim) + ros_gz 物理引擎套件："
  echo "       sudo bash deploy/setup_ros2_gazebo_sim.sh --install"
  exit 0
fi

if [ "${UBUNTU_CODENAME}" = "resolute" ]; then
  echo "=== [Ubuntu 26.04 resolute] 安装 ros-lyrical-ros-gz + ros-lyrical-cv-bridge ==="
  apt-get update -y
  apt-get install -y ros-lyrical-ros-gz ros-lyrical-ros-gz-image ros-lyrical-ros-gz-bridge ros-lyrical-cv-bridge
  echo "=== 安装完成！一键启动 Modern Gazebo + smartcar_2026 桥接 ==="
  echo "  终端 1：bash deploy/gz_win.sh   |   终端 2：bash deploy/gz_menu.sh"
elif [ "${UBUNTU_CODENAME}" = "jammy" ]; then
  echo "=== [Ubuntu 22.04 jammy] 安装 ROS 2 Humble + Gazebo ==="
  apt-get update -y && apt-get install -y curl gnupg lsb-release git python3-colcon-common-extensions
  curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
    > /etc/apt/sources.list.d/ros2.list
  apt-get update -y
  apt-get install -y ros-humble-desktop ros-humble-gazebo-ros-pkgs ros-humble-cv-bridge
else
  echo "[提示] 未预设的 Ubuntu 代号: ${UBUNTU_CODENAME}，请手动安装对应 ROS 2 发行版的 ros-<distro>-ros-gz。"
  exit 1
fi
