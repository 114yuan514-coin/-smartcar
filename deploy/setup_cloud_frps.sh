#!/usr/bin/env bash
# =====================================================================
# 云服务器一键部署 frps + UFW 放行 + iperf3 上行测速服务
# 适用系统：Ubuntu 20.04 / 22.04 (x86_64)
# 用法：sudo bash deploy/setup_cloud_frps.sh
# =====================================================================
set -euo pipefail

FRP_VER="${FRP_VER:-0.61.1}"
ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) FRP_ARCH="amd64" ;;
  aarch64) FRP_ARCH="arm64" ;;
  *) echo "[错误] 不支持的架构: $ARCH"; exit 1 ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/4] 下载并安装 frps v${FRP_VER} (${FRP_ARCH}) ==="
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
PKG="frp_${FRP_VER}_linux_${FRP_ARCH}"
curl -fL "https://github.com/fatedier/frp/releases/download/v${FRP_VER}/${PKG}.tar.gz" -o "${TMP_DIR}/${PKG}.tar.gz"
tar -xzf "${TMP_DIR}/${PKG}.tar.gz" -C "$TMP_DIR"
install -m 755 "${TMP_DIR}/${PKG}/frps" /usr/local/bin/frps

echo "=== [2/4] 安装配置文件与 systemd 服务 ==="
mkdir -p /etc/frp
cp "${SCRIPT_DIR}/frps.toml" /etc/frp/frps.toml
cp "${SCRIPT_DIR}/frps.service" /etc/systemd/system/frps.service
systemctl daemon-reload
systemctl enable --now frps

echo "=== [3/4] 放行云端防火墙端口 (仍须在阿里云/腾讯云控制台安全组放行!) ==="
if command -v ufw >/dev/null 2>&1; then
  ufw allow 7000/tcp comment "smartcar frps"
  ufw allow 6000/tcp comment "smartcar ssh"
  ufw allow 19000/udp comment "smartcar 20Hz udp ctrl"
  ufw allow 19001/tcp comment "smartcar tcp switch_auto"
  ufw allow 19002/tcp comment "smartcar video tcp"
  ufw allow 19002/udp comment "smartcar video udp"
  ufw allow 5201/tcp comment "smartcar iperf3"
  ufw allow 5201/udp comment "smartcar iperf3 udp"
fi

echo "=== [4/4] 安装并后台启动 iperf3 测速服务端（可选） ==="
if ! command -v iperf3 >/dev/null 2>&1; then
  apt-get update -y && apt-get install -y iperf3
fi
pgrep -x iperf3 >/dev/null || nohup iperf3 -s -D >/dev/null 2>&1 || true

echo "=== 部署完成！状态核验 ==="
systemctl --no-pager status frps | head -n 12
ss -tulnp | grep -E '7000|5201' || true
echo "[提醒] 别忘了在云厂商网页控制台安全组放行：TCP 7000/6000/19001/19002/5201 + UDP 19000/19002！"
