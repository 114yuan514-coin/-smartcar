# smartcar_2026 (V1.0.7) — 2026 室外 5G 远程驾驶无人车全链路工程（XT-NetRC）

> 当前封版版本：`V1.0.7`（唯一版本真源：[version.py](version.py)，同步展示于启动安检门、8088 3D 演示页面顶栏/标题栏与发布包命名 `smartcar_2026_V1.0.7`）。  
> 面向 2026 第二十一届全国大学生智能汽车竞赛（室外赛项二：室外 5G 远程驾驶无人车赛）的实车化工程代码库与双轨闭环仿真平台。  
> 单一代码库承诺：主轨（Python + OpenCV + Three.js 3D）、附轨（ROS 2 Lyrical + Modern Gazebo 10.7 3D 物理引擎）与上实车共用 100% 同一套 `vision/` + `fsm/` + `drivers/` 核心代码，仅通过 JSON 标定相机几何与场景参数。  
> 通信配置：中国电信 5G（APN: `ctnet`）+ FRP 内网穿透（默认占位模拟公网 IP `203.0.113.10`，部署真云服可用 `tools/sync_cloud_ip.py` 一键替换）。  
> 详细技术方案与架构设计见：[docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md)。

---

## V1.0.7 核心特性与升级亮点

1. 8 条上车红线 0 违规 & Python 3.8 实车兼容：
   - 主循环零阻塞 `sleep` / 零逐帧同步落盘（异步黑匣子 `utils/blackbox.py`） / 唯一 `VideoCapture` 入口（[drivers/camera.py](drivers/camera.py)）/ 底层舵机强限幅 `±30°` + `dt` 归一化角速度限幅 `150°/s` + 摄像头 USB 断流超时急停（`0.35s`）+ 帧序号去重 + 线程安全底盘锁 + 8 条红线 AST 扫雷 0 违规。
2. 真图反过拟合实测通过的 6 大核心视觉 + 6 TOPS NPU/HSV 双保险：
   - 横排三灯门架 + 驻车时序差分（[vision/traffic_light.py](vision/traffic_light.py)）：三圆共线几何聚类 + 3:1 炭黑箱回退 + `64×64` 无量纲 LED 亮珠提取 + 暗光自发光物理亮度下限守卫（`p98 / v_core >= 140`）+ 红灯基线时序差分 + 斑马线起步 `1.15s` 云台抬头扫地屏蔽（抗阴天误判红灯、强光晒白绿灯与塑料蜂窝反光）。
   - 曝光不变 2D 斑马线检测（[vision/zebra.py](vision/zebra.py)）：`min(R,G,B)` 全局 + 局部邻域相对白度（抗半幅斑驳树影）+ `cv2.minAreaRect` 2D 条纹聚类 + 75% 分位底边抗野点。
   - 4 号停车区双线索识别 + 200Hz IMU 航向锁（[vision/parking.py](vision/parking.py) + [fsm/race_fsm.py](fsm/race_fsm.py)）：地平线以下细黄胶带相对色度比 + 本道白线透视走廊门控 + 实心蓝板接地铁律（红道） / 动态地平线立面凸出几何（蓝道，抗蓝地同色与远处蓝天）+ 入库末段 IMU 航向锁 + 编码器断线物理超时兜底。
   - 分侧相对白度循迹 & 透视缩放双锥桶绕障（[vision/lane_tracker.py](vision/lane_tracker.py) + [vision/cones.py](vision/cones.py)）：左右半幅独立相对白度（免疫半阴半阳树影）+ 透视白线安全边界约束（全程防压白线）+ 远景动态修正与近距单桶锁向 + 1.1m 极限紧邻双桶回正抢断 + 出第 2 桶大偏航角（`>10°`）自动限速防甩尾。
   - 异步 NPU 推理 + HSV 无感降级双保险（[vision/npu_detector.py](vision/npu_detector.py) + [vision/npu_fallback.py](vision/npu_fallback.py)）：预留 YOLOv8/RKNN 异步推理接入，超时（`>80ms`）或连续 2 帧异常自动降级纯 HSV 完赛。
3. 两轮博弈速度档（保底稳完赛 + 竞速档 `<23.5s`）：
   - 一轮保底档：主轨实测 `28.9s ~ 29.9s`，Gazebo 实测 `~27.0s ~ 27.4s`，0 罚时、`+5` 高清扫码。
   - 二轮竞速档：主轨实测 `22.9s ~ 23.2s`（含 32 路边混合干扰、斜逆光、域随机化与 1.25m 紧邻双桶），Gazebo 实测 `~23.45s ~ 23.95s`（全程防压白线 `max|y| <= 0.30m`，双桶安全距 `0.35m ~ 0.44m`）。
4. 双轨高保真 3D 闭环仿真 & 自由组合可视化控制台：
   - 主轨（8088 网页 3D 可视化 Pro）（[sim/web_3d_server.py](sim/web_3d_server.py) + [sim/web_3d_viewer.html](sim/web_3d_viewer.html)）：60FPS Three.js 3D 视窗 + 右下角双摄真实 OpenCV AR-HUD；支持速度档（保底/冲刺）× 赛道底色（红/蓝）× 光照故障（晴天/阴天/斜逆光强反光/晒白绿灯/红灯卡死）× 域随机化（树影/颠簸/畸变/打滑）任意正交自由组合，并支持手动 5G 键盘遥控第 1 阶段与 5G 断网注入。
   - 附轨（ROS 2 Lyrical + Modern Gazebo 10.7 物理闭环）（[sim/build_gz_world.py](sim/build_gz_world.py) + [sim/ros2_bridge.py](sim/ros2_bridge.py) + [sim/gz_referee.py](sim/gz_referee.py)）：
     - 1:1 官方 1-2-3-4 物理赛场 SDF（支持 `sunny / glare / cloudy / sunset` 四种太阳光照、树冠硬阴影、路边 3D 蓝帐篷、锥桶偏移 `--cone-jitter`、独立可移动 4 号区 3D 蓝挡板）；
     - 全程锁步 Gazebo `/clock` 仿真时钟（`use_sim_time:=true`，低 RTF 软渲染不漂移）+ `PosePublisher` 真值位姿裁判（严格判定 `max|y| <= 0.435m` 防压白线）；
     - 配套极简交互控制台 `~/gz`（[deploy/gz_menu.sh](deploy/gz_menu.sh)）与一键窗口启动 `~/gz_win`（[deploy/gz_win.sh](deploy/gz_win.sh)），支持单键重跑冲刺/保底、3 连跑压测、实时移动 3D 蓝挡板（`LEFT/RIGHT`）、一键切换 3D 窗口光照与偏移。

---

## 目录结构

```text
smartcar_2026/
├── main.py                                  # 唯一封版实车主入口
├── config_launcher.py                       # 发车安检门（参数/5G/看门狗/状态锁清零）
├── version.py                               # 唯一版本真源 (V1.0.7)
├── requirements.txt                         # Python 核心依赖
├── configs/                                 # 7 套全参数化场景配置（主轨 5 套 + Gazebo 2 套）
│   ├── config_sunny.json                    # 一轮保底·正午晴天红道 (<30s)
│   ├── config_cloudy.json                   # 一轮保底·阴天蓝道顺时针 (<30s)
│   ├── config_glare.json                    # 一轮保底·斜逆光强反光 (<30s)
│   ├── config_sprint_sunny.json             # 二轮竞速档·红道 (<23.5s, 实测 23.1~23.2s)
│   ├── config_sprint_cloudy.json            # 二轮竞速档·蓝道 (<23.5s, 实测 22.9~23.1s)
│   ├── config_gazebo_sunny.json             # Modern Gazebo 保底档 (2.65 m/s)
│   └── config_gazebo_sprint_sunny.json      # Modern Gazebo 竞速档 (<24s)
├── vision/                                  # 6 大实车化视觉 + 异步 NPU/HSV 双保险
│   ├── blue_board.py                        # 蓝挡板三态发车锁 + 15帧防污染中位数背景标定
│   ├── lane_tracker.py                      # 分侧相对白度循迹 + 分行透视半宽 + PD 防抖
│   ├── zebra.py                             # 相对白度 + minAreaRect 2D 斑马线聚类
│   ├── traffic_light.py                     # 横排三灯双定位 + 无量纲 LED + 亮度守卫 + 时序差分
│   ├── cones.py                             # 透视白线走廊门控 + 远景动态修正 + NPU 融合入口
│   ├── parking.py                           # 细黄线 + 白线走廊蓝板 + 红/蓝双道兼容 + NPU 融合
│   ├── qr_align.py                          # 4号区左右独立扫码云台偏角 + 过曝自降曝
│   ├── npu_detector.py                      # 6 TOPS NPU 异步推理插件层
│   └── npu_fallback.py                      # NPU 超时(>80ms)/异常自动切 HSV 双保险
├── fsm/                                     # 6 阶段单向状态机 + 舵机限速 + 16s 防判负看门狗
├── drivers/                                 # 硬件抽象层（双摄/V4L2曝光/底盘/IMU编码器/云台/语音）
├── net/                                     # 20Hz UDP 两级看门狗 + TCP 硬锁切换 + 自适应图传
├── utils/                                   # 异步黑匣子落盘 + 车端体检 + 第一视角 AR-HUD
├── tools/                                   # V4L2 曝光标定工具 + 云服 IP/Token 一键同步脚本
├── assets/                                  # 语音播报 wav 及 Windows 生成脚本
├── deploy/                                  # FRP / systemd / udev / 电信5G / Gazebo 一键脚本
│   ├── gz_win.sh                            # 终端1：一键启动 Gazebo 3D 赛道窗口 (~/gz_win)
│   ├── gz_menu.sh                           # 终端2：交互式一键控车/换挡板/切光照菜单 (~/gz)
│   ├── test_gz_full_race.sh                 # Gazebo 单场无头全赛程自动验收
│   └── test_gz_env_matrix.sh                # Gazebo 6 场多变量复杂环境矩阵压测
├── sim/                                     # 主轨 3D Web 仿真 Pro + Modern Gazebo 10.7 桥接与裁判
│   ├── world.py / camera_renderer.py / sim_runner.py
│   ├── web_3d_server.py / web_3d_viewer.html
│   ├── build_gz_world.py / ros2_bridge.py / gz_referee.py
│   ├── models/xt_netrc_2026/model.sdf       # Modern Gazebo 10.7 阿克曼车模 + 双摄 + 云台 + IMU
│   └── worlds/smartcar_track_2026.sdf       # 动态生成的 1:1 官方 1-2-3-4 赛道 SDF
├── docs/
│   ├── TECHNICAL_DESIGN.md                  # 系统架构、状态机、视觉算法与实车标定技术方案
│   ├── SDK_ANALYSIS_TEMPLATE.md             # 官方 SDK 拆解与接口映射模板
│   └── real_site_samples/                   # 5 张真实赛场参考图 + 反过拟合盲测脚本
└── tests/
    ├── audit_redlines.py                    # 8 条上车红线自动扫雷器（含 Py3.8 AST 检查）
    └── test_stage1_skeleton.py              # 23 项零硬件端到端工程骨架自检
```

---

## 已验证测试成绩（Ubuntu 实测全绿）

| 验证项 | 命令（在项目根目录执行） | 实测结果 |
|---|---|---|
| 8 条上车红线扫雷 | `python3 tests/audit_redlines.py` | 0 处违规 [PASS]（核心源码 + 7 份 JSON） |
| 工程骨架闭环自检 | `python3 tests/test_stage1_skeleton.py` | 23/23 PASS（限幅/看门狗/5G TCP 图传/真 1080P/NPU/异步黑匣子全过） |
| 主轨 14 场魔鬼烤机 | `python3 sim/sim_runner.py --mode stress-suite` | 14/14 PASS（竞速档 `23.0~23.4s` / 保底档 `28.8~29.9s`，含域随机化与 1.1m 紧邻双桶，0 罚时 `+5` 扫码） |
| Modern Gazebo 6 场多变量矩阵 | `bash deploy/test_gz_env_matrix.sh` | 6/6 PASS（竞速/保底 × 晴天/强逆光/阴天/夕阳 × 左右挡板 × 锥桶偏移，`max\|y\| <= 0.33m`，双桶距 `0.35~0.44m`） |
| 真实赛场实拍反过拟合盲测 | `analyze_real_sample.py` + `analyze_real_zebra_parking.py` | 35/35 PASS（横排三灯 `17/17` + 生产版斑马线/停车区 `18/18`，含 `0.7x/1.0x/1.2x`） |

---

## 快速启动

### 0. 进入项目根目录（后续所有指令均在该目录直接复制运行）

请将 `~/<项目路径>` 替换为你的实际项目目录（例如 `~/smartcar_2026`）：

```bash
cd ~/<项目路径>
```

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 分项自检与回归测试

8 条上车红线自动扫雷：

```bash
python3 tests/audit_redlines.py
```

23 项零硬件工程骨架单元测试：

```bash
python3 tests/test_stage1_skeleton.py
```

主轨 14 场魔鬼烤机（保底 + 竞速 + 域随机化 + 紧邻双桶）：

```bash
python3 sim/sim_runner.py --mode stress-suite
```

真实赛场实拍图反过拟合盲测（横排三灯 + 斑马线与 4 号停车区）：

```bash
python3 docs/real_site_samples/analyze_real_sample.py
python3 docs/real_site_samples/analyze_real_zebra_parking.py
```

### 3. 启动 8088 实时 3D 网页仿真 Pro

启动后在浏览器打开 `http://<IP>:8088`（网页右上角支持保底/竞速 × 红/蓝道 × 晴天/阴天/斜逆光/晒白绿灯/红灯卡死 × 域随机化自由组合）：

```bash
python3 -u sim/web_3d_server.py --port 8088
```

如需启动时直接进入竞速档 + 斜逆光强反光：

```bash
python3 -u sim/web_3d_server.py --port 8088 --preset sprint_glare
```

### 4. Modern Gazebo 10.7 3D 物理仿真（Ubuntu 桌面）

终端 1 — 启动 Gazebo 3D 赛道窗口（默认晴天，也可带参如 `bash deploy/gz_win.sh LEFT glare 0.04`）：

```bash
bash deploy/gz_win.sh
```

终端 2 — 启动交互式一键控车菜单（单键跑保底/竞速、3 连跑压测、按 `[4]` 实时移动 3D 蓝挡板、按 `[6]` 切换强逆光/阴天/夕阳）：

```bash
bash deploy/gz_menu.sh
```

无头全自动跑 6 场多变量复杂环境矩阵验收：

```bash
bash deploy/test_gz_env_matrix.sh
```

### 5. 实车 / 模拟启动安检门

```bash
python3 config_launcher.py --cfg configs/config_sunny.json --sim
```

---

## 上实车前 1 分钟校准清单

1. 替换云服务器公网 IP 与 Token：运行 `python3 tools/sync_cloud_ip.py --ip <你的云服IP> --mode real --token <你的Token>` 一键同步 `deploy/frpc.toml` 与全部 `configs/*.json`；
2. 标定相机曝光与几何行号：运行 `python3 tools/calibrate_v4l2_exposure.py --dev /dev/cam_front` 标定前摄/云台手动曝光，实车静置后在 `configs/*.json` 中按实拍图微调 `camera.horizon_y`、`vision.zebra_stop_y`、`vision.cone_roi_y1 / cone_avoid_start_y / cone_avoid_full_y / cone_passed_min_y`；
3. 接入实车 NPU 框：在 `configs/*.json` 中填入 `vision.npu_model_path`，`AsyncNpuDetector` 与 `NpuHsvDualInsurance` 将自动启用异步融合与超时回退 HSV 双保险。
