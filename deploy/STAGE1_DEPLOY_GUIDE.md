# 阶段 1.1 部署与联调指南（中国电信 5G + 模拟云服务器 IP）

> **当前状态**：
> - 5G 流量卡：**中国电信 5G**（APN：`ctnet`，车端 5G 网卡常见名：`wwan0` / `usb0`）
> - 云服务器 IP：**暂用模拟公网 IP `203.0.113.10`**（RFC 5737 标准公网测试段，后续买到真云服只需替换这 1 个 IP，其余代码零改动！）
> - 模拟车端：本地 VMware Ubuntu 虚拟机（`yuan@192.168.64.128`）

---

## 一、云服务器端口放行清单（安全组 + 系统防火墙）

购买阿里云/腾讯云轻量应用服务器（Ubuntu 20.04/22.04，就近地域，峰值带宽建议 `≥ 10Mbps`）后，在云厂商控制台安全组放行以下端口：

| 端口 | 协议 | 用途 | 对应 FRP 规则 |
| :--- | :--- | :--- | :--- |
| `7000` | TCP | FRP 握手主控口 | `frps.toml: bindPort` |
| `6000` | TCP | 车端 SSH 远程登录映射口 | `car_ssh` (`22 -> 6000`) |
| `19000` | UDP | 20Hz 5G 遥控心跳与控制指令口 | `car_udp_ctrl` (`19000 -> 19000`) |
| `19001` | TCP | 2 号区 `SWITCH_AUTO` 切自主可靠指令口 | `car_tcp_switch` (`19001 -> 19001`) |
| `19002` | TCP/UDP | 5G 实时图传口（低延迟档/保命档/高清扫码档） | `car_video_tcp` / `car_video_udp` |
| `5201` | TCP/UDP | `iperf3 -c <CLOUD_IP> -t 10` 上行测速口（推荐） | `iperf3 -s` |

---

## 二、现在就能跑通的“模拟云服务器 IP”离线验收（无需买云服）

1. **在 Windows PowerShell 将工程同步到 Ubuntu 模拟车端 (`192.168.64.128`)**：
   ```powershell
   scp -r "D:\works(really)\smartcar_2026" yuan@192.168.64.128:~/
   ```
2. **登录 Ubuntu 模拟车端并跑通 4 项模拟链路验收**：
   ```bash
   ssh yuan@192.168.64.128
   cd ~/smartcar_2026
   # 1) 启动安检门校验三套 JSON 配置（正午/阴天/逆光）
   python3 config_launcher.py --cfg configs/config_sunny.json --sim
   python3 config_launcher.py --cfg configs/config_cloudy.json --sim
   python3 config_launcher.py --cfg configs/config_glare.json --sim

   # 2) 运行模拟云 IP 全链路验证（20Hz UDP、0.3s 降速、0.8s 急停、TCP 19001 硬锁）
   python3 deploy/cloud_sim_verifier.py

   # 3) 运行 8 条红线自动扫雷 & 全骨架闭环自检
   python3 tests/audit_redlines.py
   python3 tests/test_stage1_skeleton.py
   ```
3. **局域网跨机模拟验证（Windows 远控端 <-> Ubuntu 模拟车端）**：
   - 在 Ubuntu 端启动仿真主程序：
     ```bash
     python3 config_launcher.py --cfg configs/config_sunny.json --sim --run
     ```
   - 在另一终端（或 Windows 装好 Python 后）测试 20Hz 发包 + 断网急停 + TCP 切自主：
     ```bash
     python3 net/remote_client.py --ip 192.168.64.128 --udp-port 19000 --tcp-port 19001 --switch-auto
     ```

---

## 三、中国电信 5G 专项调优与避坑要点

1. **电信 5G CGNAT 保活**：中国电信 5G 默认分配 `100.64.x.x` 运营商大内网 IP 且对空闲 NAT 会话回收较快；`deploy/frpc.toml` 已开启：
   - `loginFailExit = false`（防止 5G 拨号慢于 systemd 启动导致 `frpc` 退出）
   - `transport.tcpMux = true` + `heartbeatInterval = 15` / `heartbeatTimeout = 45`
2. **防电信部分基站 UDP QoS 限速**：
   - 遥控通道走极轻量 20Hz UDP（每包 `< 20B`，`< 4kbps`，不会被限速）；
   - 2 号区切自主指令走可靠 `TCP 19001`；
   - 图传 `19002` 同时映射 TCP 与 UDP，默认优先 TCP 主通道防分片丢包；
   - 实车上如遇大包丢包，可执行：`sudo ip link set dev wwan0 mtu 1420`。
3. **赛前防判局域网（+200s）铁律**：
   ```bash
   nmcli radio wifi off
   ip route | grep default   # 必须看到 dev wwan0 或 dev usb0，绝不能是 wlan0！
   ```
4. **双卡冗余建议（面向阶段 4/6 正式赛）**：当前主卡已定**中国电信 5G**，临近省赛/国赛建议额外备一张移动或联通 5G 卡防单基站拥堵。

---

## 四、后续购买真实云服务器后的“1 分钟切换清单”

假设买到的公网 IP 为 `<REAL_CLOUD_IP>`：

1. **云端部署 `frps`**：把 `deploy/` 传到云服务器，执行：
   ```bash
   sudo bash deploy/setup_cloud_frps.sh
   ```
2. **修改车端 IP（仅改 2 处）**：
   - `deploy/frpc.toml`：`serverAddr = "<REAL_CLOUD_IP>"`
   - `configs/config_*.json`：`"cloud_ip": "<REAL_CLOUD_IP>"`，`"cloud_ip_mode": "real"`
3. **车端部署 `frpc` 并设为开机自启**：
   ```bash
   sudo bash deploy/setup_car_frpc_telecom5g.sh <REAL_CLOUD_IP>
   ```
4. **用手机开热点给笔记本（彻底断开局域网），做 3 项公网实测**：
   - `ssh yuan@<REAL_CLOUD_IP> -p 6000`
   - `python3 net/remote_client.py --ip <REAL_CLOUD_IP> --udp-port 19000 --tcp-port 19001 --switch-auto`（拔掉热点验证 0.3s 降速 / 0.8s 急停）
   - `iperf3 -c <REAL_CLOUD_IP> -t 10`（实测电信 5G 上行带宽）
