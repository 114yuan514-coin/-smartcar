# smartcar_2026 (V1.0.2) — 2026 室外 5G 远程驾驶无人车全链路工程（XT-NetRC）

> 当前封版版本：**`V1.0.2`**（唯一版本真源：[version.py](version.py)，同步展示于启动安检门、3D 演示页面顶栏/标题栏与发布包命名 `smartcar_2026_V1.0.2`）。  
> 面向 **2026 第二十一届全国大学生智能汽车竞赛（室外赛项二：室外 5G 远程驾驶无人车赛）** 的实车化工程代码库与双轨闭环仿真平台。  
> 通信配置：**中国电信 5G（APN: `ctnet`）** + **FRP 内网穿透**（默认占位模拟公网 IP `203.0.113.10`，部署真云服仅需替换 `CLOUD_IP`）。

---

## 核心特性（全部面向实车物理规律，拒绝仿真走捷径）

1. **8 条上车红线 0 违规**：主循环零阻塞 `sleep`/零逐帧落盘/唯一 `VideoCapture` 入口（[drivers/camera.py](drivers/camera.py)）/底层舵机强限幅 `±30°` + `dt` 归一化角速度限幅 `150°/s`（20Hz 为 `7.5°/帧`，50Hz 为 `3.0°/帧`）+ 摄像头 USB 断流超时急停（`0.35s`）+ 帧序号去重 + 线程安全底盘锁。
2. **真图反过拟合实测通过的 3 大核心视觉**（全部经 5 张真实室外操场实拍图 × `0.7x / 1.0x / 1.2x` 曝光盲测验证，所有关键阈值已接入 JSON 实时生效）：
   - **横排三灯门架 + 驻车时序差分**（[vision/traffic_light.py](vision/traffic_light.py)）：三圆共线几何聚类（`d/r ∈ [2.1, 5.5]`）+ 3:1 炭黑箱回退 + `64×64` 无量纲 `Y + minor` LED 亮珠提取 + 红灯基线时序差分（抗阴天/过曝/太阳晒塑料蜂窝反光/强光晒白绿灯）。
   - **曝光不变 2D 斑马线检测**（[vision/zebra.py](vision/zebra.py)）：`min(R,G,B)` 全局 + 局部邻域相对白度（抗半幅斑驳树影）+ `cv2.minAreaRect` 旋转外接矩形聚类 + 75% 分位底边抗野点 + 瞬时闪断迟滞容错。
   - **4 号停车区双线索识别 + IMU 航向锁定**（[vision/parking.py](vision/parking.py) + [fsm/race_fsm.py](fsm/race_fsm.py)）：地平线以下细黄胶带相对色度比 + 本道白线透视走廊门控 + 实心蓝板接地铁律（红道） / 三维立面凸出地平线接地轮廓过滤（蓝道，抗蓝天与远处建筑）+ 多帧投票 + 入库末段 200Hz IMU 航向锁定融合。
3. **斑驳树影循迹 & 透视缩放避障 & 真 5G 图传**：
   - **分侧相对白度循迹**（[vision/lane_tracker.py](vision/lane_tracker.py)）：左右半幅独立相对白度（免疫半阴半阳树影）+ 动态中心外扫起点 + 分行透视半宽 `row_half_widths` + `dt` 归一化微分限幅。
   - **透视缩放双锥桶绕障**（[vision/cones.py](vision/cones.py) + [fsm/race_fsm.py](fsm/race_fsm.py)）：面积上限与让道偏移按 `bottom_y` 透视比例动态缩放 + 2 帧防反光闪断通过防抖 + 单桶锁向记忆 + 漏计桶双线索防卡关兜底。
   - **真 5G TCP 推流与硬件真 1080P 切换**（[net/video_stream.py](net/video_stream.py) + [drivers/camera.py](drivers/camera.py)）：后台 TCP 长度前缀帧推流服务（`19002` 端口，`maxlen=1` 丢旧保新）；进入 `STAGE_6_FINISH` 时真正切换云台摄像头硬件采集分辨率至 `1920x1080`，并支持 V4L2 曝光控制项自动探测与范围钳位。
4. **高保真双轨仿真 & 实时 3D 可视化 Pro**：
   - 轨道一：纯 Python + OpenCV 闭环阿克曼仿真 + 分段曲率积分投影 + **云台真 3D 针孔透视投影** + **Sim-to-Real 域随机化**（斑驳树影/颠簸俯仰/色温漂移/120° 桶形畸变/5G 时延/编码器打滑）+ **60FPS Three.js 3D 实时可视化**。
   - 轨道二：ROS 2 / Gazebo 话题桥接 + 含 Gazebo 阿克曼/双摄/IMU 插件与统一轮径（`R=0.0398m`, 周长 `25.0cm`）的 URDF 车模（[sim/urdf/xt_netrc_2026.urdf](sim/urdf/xt_netrc_2026.urdf)）+ 标准 2026 赛道 SDF 世界文件（[sim/worlds/smartcar_track_2026.world](sim/worlds/smartcar_track_2026.world)）。

---

## 目录结构

```text
smartcar_2026/
├── main.py                                  # 唯一封版实车主入口
├── config_launcher.py                       # 发车安检门（参数/5G/看门狗/状态锁清零）
├── requirements.txt                         # Python 核心依赖
├── configs/                                 # 5 套全参数化配置（含 horizon_y & 锥桶标定行号）
│   ├── config_sunny.json                    # 一轮保底·正午晴天红道 (<30s)
│   ├── config_cloudy.json                   # 一轮保底·阴天蓝道顺时针 (<30s)
│   ├── config_glare.json                    # 一轮保底·斜逆光强反光 (<30s)
│   ├── config_sprint_sunny.json             # 二轮国一冲刺·红道 (<25s, 实测 24.1s)
│   └── config_sprint_cloudy.json            # 二轮国一冲刺·蓝道 (<25s, 实测 24.1s)
├── vision/                                  # 6 大实车化视觉 + NPU/HSV 双保险
│   ├── blue_board.py                        # 蓝挡板三态发车锁
│   ├── lane_tracker.py                      # 相对白度循迹 + 分行透视半宽 + PD 防抖
│   ├── zebra.py                             # 相对白度 + minAreaRect 2D 斑马线聚类
│   ├── traffic_light.py                     # 横排三灯双定位 + 无量纲 LED + 驻车时序差分
│   ├── cones.py                             # 透视白线走廊门控 + 单桶锁向 + NPU 融合入口
│   ├── parking.py                           # 细黄线 + 白线走廊蓝板 + 多帧投票 + NPU 融合入口
│   └── npu_fallback.py                      # 6 TOPS NPU 超耗时自动降级 HSV 双保险
├── fsm/                                     # 6 阶段单向状态机 + 舵机限速 + 16s 防判负看门狗
├── drivers/                                 # 硬件抽象层（双摄/底盘/IMU编码器/云台/非阻塞语音）
├── net/                                     # 20Hz UDP 两级看门狗 + TCP 硬锁切换 + 自适应图传
├── utils/                                   # 黑匣子日志 + 车端体检 + 第一视角 AR-HUD 叠加
├── assets/                                  # 语音播报 wav 及 Windows 生成脚本
├── deploy/                                  # FRP / systemd / udev / 电信5G / ROS2 部署脚本
├── sim/                                     # 闭环物理仿真 + 3D Web Pro 可视化 + ROS2 桥接 & URDF
├── docs/
│   ├── SDK_ANALYSIS_TEMPLATE.md             # 官方 SDK 拆解与接口映射模板
│   └── real_site_samples/                   # 5 张真实赛场参考图 + 反过拟合盲测脚本
└── tests/
    ├── audit_redlines.py                    # 8 条上车红线自动扫雷器
    └── test_stage1_skeleton.py              # 零硬件端到端骨架自检
```

---

## 已验证测试成绩（Ubuntu 实测）

| 验证项 | 命令 | 实测结果 |
|---|---|---|
| **8 条上车红线扫雷** | `python3 tests/audit_redlines.py` | **0 处违规 [PASS]**（核心源码 + 5 份 JSON） |
| **工程骨架闭环自检** | `python3 tests/test_stage1_skeleton.py` | **14/14 PASS**（含 5G TCP 推流回环、真 1080P 切分辨率、半阴树影循迹、IMU 停车航向锁） |
| **11 场景魔鬼烤机** | `python3 sim/sim_runner.py --mode stress-suite` | **11/11 PASS**（保底 `28.8~29.4s`，国一冲刺红/蓝道 `24.0s`，域随机化 `28.9s`，`+0s` 罚时 `+5` 扫码） |
| **多配置随机干扰压测** | 4 配置 × 未知随机 `chaos` 种子 + 域随机化盲测 | **全通过**（左/右停车位全覆盖，`0` 撞桶，`0` 压线，`max\|Δsteer\|=7.50°/帧`） |
| **真实赛场实拍反过拟合盲测** | `analyze_real_sample.py` + `analyze_real_zebra_parking.py` | **35/35 PASS**（横排三灯 `17/17` + 生产版斑马线/停车区 `18/18`，含 `0.7x/1.0x/1.2x`） |
| **ROS 2 桥接契约自检** | `python3 sim/ros2_bridge.py --mock-check` | **PASS** |

---

## 快速启动

```bash
pip install -r requirements.txt

# 1. 一键全量自检（红线 + 骨架 + 10 场景烤机 + 真图盲测）
python3 tests/audit_redlines.py
python3 tests/test_stage1_skeleton.py
python3 sim/sim_runner.py --mode stress-suite
python3 docs/real_site_samples/analyze_real_sample.py
python3 docs/real_site_samples/analyze_real_zebra_parking.py

# 2. 启动 60FPS 3D 闭环可视化 Pro（浏览器打开 http://<IP>:8088）
python3 -u sim/web_3d_server.py --port 8088

# 3. 实车/模拟启动安检门
python3 config_launcher.py --cfg configs/config_sunny.json --sim
```

## 上实车前 1 分钟校准清单

1. **替换云服务器公网 IP**：将 `deploy/frpc.toml` 与 `configs/*.json` 中的模拟 IP `203.0.113.10` 及占位 Token 替换为真实云服配置；
2. **标定相机几何行号**：实车静置后在 `configs/*.json` 中按实拍图微调 `camera.horizon_y`、`vision.zebra_stop_y`、`vision.cone_roi_y1 / cone_avoid_start_y / cone_avoid_full_y / cone_passed_min_y`；
3. **接入实车 NPU 框**：`ConeDetector.detect_nearest(..., npu_cone_boxes=...)` 与 `ParkingZoneDetector.update(..., npu_board_boxes=...)` 已预留直接融合接口。
