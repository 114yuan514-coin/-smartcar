#!/usr/bin/env bash
# =====================================================================
# 双轨仿真 · 路线二：Ubuntu ROS 2 Humble + Gazebo 11 + XT-NetRC 3D 仿真环境引导脚本
# 对标开源仿真仓：https://github.com/JamieK32/remote5g_ws
# 说明：
#   - 推荐 Ubuntu 22.04 (ROS 2 Humble)；若为 Ubuntu 20.04 则对应 ROS 2 Foxy。
#   - 默认以 --check 只检查环境不擅自改动系统；确认安装请加 --install。
# =====================================================================
set -euo pipefail

MODE="${1:---check}"
UBUNTU_CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME:-unknown}")"
echo "=== [ROS 2 + Gazebo 3D 仿真环境体检] Ubuntu=${UBUNTU_CODENAME} | 模式=${MODE} ==="

if command -v ros2 >/dev/null 2>&1; then
  echo "  [OK] 已检测到 ros2: $(which ros2)"
else
  echo "  [未安装] 当前未检测到 ros2"
fi

if command -v gazebo >/dev/null 2>&1; then
  echo "  [OK] 已检测到 gazebo: $(gazebo --version | head -n 1)"
else
  echo "  [未安装] 当前未检测到 gazebo"
fi

if [ "${MODE}" != "--install" ]; then
  echo ""
  echo "【下一步操作指引】"
  echo "  1) 若使用当前虚拟机快速验证算法闭环（零依赖、不吃 GPU）："
  echo "       python3 sim/sim_runner.py --mode full-auto --cfg configs/config_sunny.json"
  echo "       python3 sim/sim_runner.py --mode stress-suite"
  echo "  2) 若要在本机部署完整 ROS 2 Humble + Gazebo 11 3D 物理仿真（建议 Ubuntu 22.04 且 VMware 分配 >=4GB 内存）："
  echo "       sudo bash deploy/setup_ros2_gazebo_sim.sh --install"
  exit 0
fi

if [ "${UBUNTU_CODENAME}" != "jammy" ]; then
  echo "[提示] 检测到 Ubuntu 代号为 ${UBUNTU_CODENAME}（ROS 2 Humble 官方对应 Ubuntu 22.04 jammy）。"
  echo "       请确认 apt 源匹配对应 ROS 2 发行版后再安装。"
  exit 1
fi

echo "=== [1/3] 配置 ROS 2 Humble 官方源并安装桌面版 + Gazebo + cv_bridge ==="
apt-get update -y && apt-get install -y curl gnupg lsb-release git python3-colcon-common-extensions
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu jammy main" \
  > /etc/apt/sources.list.d/ros2.list
apt-get update -y
apt-get install -y ros-humble-desktop ros-humble-gazebo-ros-pkgs ros-humble-cv-bridge

echo "=== [2/3] 拉取 XT-NetRC 阿克曼 ROS 2 + Gazebo 仿真工作空间 (remote5g_ws) ==="
WS_DIR="${HOME}/remote5g_ws"
if [ ! -d "${WS_DIR}" ]; then
  git clone https://github.com/JamieK32/remote5g_ws.git "${WS_DIR}"
fi
cd "${WS_DIR}"
set +u
source /opt/ros/humble/setup.bash
set -u
colcon build --symlink-install

echo "=== [3/3] 安装完成！启动 Gazebo 3D 仿真 + smartcar_2026 桥接节点命令 ==="
echo "  终端 1（拉起 Gazebo 3D 赛道与 XT-NetRC 车模）："
echo "    source /opt/ros/humble/setup.bash && source ~/remote5g_ws/install/setup.bash"
echo "    ros2 launch <对应launch文件>"
echo "  终端 2（拉起 smartcar_2026 核心算法桥接）："
echo "    source /opt/ros/humble/setup.bash"
echo "    cd ~/smartcar_2026 && python3 sim/ros2_bridge.py --cfg configs/config_sunny.json"
