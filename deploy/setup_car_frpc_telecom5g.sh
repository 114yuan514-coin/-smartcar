#!/usr/bin/env bash
# =====================================================================
# 车端/Ubuntu 虚拟机一键部署 frpc + 中国电信 5G 合规检查脚本
# 用法：
#   模拟模式（使用模拟 IP，仅安装配置并检查）：
#     sudo bash deploy/setup_car_frpc_telecom5g.sh 203.0.113.10
#   正式公网模式（填入购买后的真实云服务器公网 IP）：
#     sudo bash deploy/setup_car_frpc_telecom5g.sh 47.xxx.xxx.xxx
# =====================================================================
set -euo pipefail

CLOUD_IP="${1:-203.0.113.10}"
FRP_VER="${FRP_VER:-0.61.1}"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) FRP_ARCH="amd64" ;;
  aarch64) FRP_ARCH="arm64" ;;
  *) echo "[错误] 不支持的架构: $ARCH"; exit 1 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/4] 准备车端 frpc v${FRP_VER} (${FRP_ARCH}) ==="
if [ ! -x /usr/local/bin/frpc ]; then
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  PKG="frp_${FRP_VER}_linux_${FRP_ARCH}"
  curl -fL "https://github.com/fatedier/frp/releases/download/v${FRP_VER}/${PKG}.tar.gz" -o "${TMP_DIR}/${PKG}.tar.gz"
  tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"
  install -m 755 "${TMP_DIR}/${PKG}/frpc" /usr/local/bin/frpc
else
  echo "  已检测到 /usr/local/bin/frpc，跳过下载。"
fi

echo "=== [2/4] 写入 /etc/frp/frpc.toml (serverAddr=${CLOUD_IP}) ==="
mkdir -p /etc/frp
sed "s|^serverAddr = \".*\"|serverAddr = \"${CLOUD_IP}\"|" "${SCRIPT_DIR}/frpc.toml" > /etc/frp/frpc.toml
cp "${SCRIPT_DIR}/frpc.service" /etc/systemd/system/frpc.service
systemctl daemon-reload

if [ "${CLOUD_IP}" = "203.0.113.10" ]; then
  echo "  [模拟IP模式] 当前为 RFC5737 模拟公网 IP (203.0.113.10)，仅启用配置模板，不强制连接公网。"
  echo "  本地联调请运行：python3 deploy/cloud_sim_verifier.py"
else
  systemctl enable --now frpc
  systemctl --no-pager status frpc | head -n 12
fi

echo "=== [3/4] 中国电信 5G 网卡与路由体检（防赛场误走 Wi-Fi 判局域网 +200s） ==="
echo "  当前路由表 (ip route):"
ip route || true
echo "  当前网络设备 (ip -br addr):"
ip -br addr || true
echo "  [电信 5G 实车检查清单]:"
echo "    1) 赛前必关 Wi-Fi: nmcli radio wifi off"
echo "    2) 核对电信 5G APN=ctnet 且默认路由出口为 wwan0 / usb0"
echo "    3) 若启用 MTU 优化: sudo ip link set dev wwan0 mtu 1420"
echo "    4) 上行测速命令: iperf3 -c ${CLOUD_IP} -t 10"

echo "=== [4/4] 完成 ==="
