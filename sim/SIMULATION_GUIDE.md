# smartcar_2026 双轨仿真作战手册

> **路线定位**：**主轨（纯 Python + OpenCV 闭环物理/视觉仿真，VMware 秒跑）** + **副轨（ROS 2 Humble + Gazebo 11 3D 桥接）**。
> 所有仿真均直接驱动仓库内真实 `vision/`、`fsm/`、`net/`、`drivers/` 业务代码，做到**“仿真调通即实车底座就绪”**。

---

## 一、主轨：纯 Python + OpenCV 闭环仿真（在当前 Ubuntu 虚拟机直接跑）

### 1. 核心验证项 1：全赛程 7 关视觉 + 阿克曼运动学闭环 + 2026 自动裁判计分
```bash
cd ~/smartcar_2026
# 无头模式（SSH 终端直接跑，自动出裁判成绩单 + 每阶段关键帧仪表盘截图至 sim_output/）
python3 sim/sim_runner.py --mode full-auto --cfg configs/config_sunny.json

# 若在 Ubuntu 图形桌面里，可加 --gui 实时观看第一视角+云台+2D鸟瞰仪表盘！
python3 sim/sim_runner.py --mode full-auto --cfg configs/config_sunny.json --gui
```

### 2. 核心验证项 2：5G 远程遥控交互演练（20Hz UDP + 拔热点断网急停 + TCP 切自主）
```bash
python3 sim/sim_runner.py --mode remote-interactive --cfg configs/config_sunny.json
```
终端内支持 `w/s/a/d` 控车、`1/2` 切快慢档、`v` 切 `<1Mbps` 保命流、`k` 模拟拔热点断网实测 `0.3s/0.8s` 两级急停、`auto` 发送 TCP `SWITCH_AUTO` 切自主并测试硬锁拦截。

### 3. 核心验证项 3：6 场极端工况魔鬼烤机仿真
```bash
python3 sim/sim_runner.py --mode stress-suite
```
一键自动连跑 6 场高压工况并输出汇总表：
1. 正午晴天 + 红底跑道 + 逆时针 (`config_sunny.json`)
2. 阴天树荫 + 蓝底跑道 + 顺时针 (`config_cloudy.json`)
3. 斜逆光强反光 + 红底跑道 (`config_glare.json`)
4. 5G 弱网中途断联（验证 `0.3s` 降速 + `0.8s` 急停归 0 后恢复完赛）
5. 红绿灯卡死永久不绿（验证自主停滞 `16s` 触发脱困，绝不吃 `20s` 判负）
6. 6 TOPS NPU 单帧超时 `>80ms`（验证连续 2 帧无感降级为传统 HSV 保底）

---

## 二、副轨：ROS 2 + Gazebo 3D 物理仿真桥接

1. **离线契约自检（当前虚拟机无需安装 ROS 2 即可验通）**：
   ```bash
   python3 sim/ros2_bridge.py --cfg configs/config_sunny.json --mock-check
   ```
2. **环境体检与一键部署引导**：
   ```bash
   bash deploy/setup_ros2_gazebo_sim.sh --check
   # 确认部署 Ubuntu 22.04 ROS 2 Humble + Gazebo 11 + XT-NetRC 3D 仿真仓：
   sudo bash deploy/setup_ros2_gazebo_sim.sh --install
   ```
