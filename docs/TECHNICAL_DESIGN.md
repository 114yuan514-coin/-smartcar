# smartcar_2026 技术方案与系统架构设计（V1.0.7）

面向全国大学生智能汽车竞赛（室外 5G 远程驾驶无人车赛，XT-NetRC 阿克曼平台）的全链路软件架构、视觉抗干扰算法、多重容错机制与双轨闭环仿真技术文档。

---

## 1. 系统总体架构与“单一代码库”原则

本工程遵循单一代码库设计：主轨 3D 网页仿真、附轨 ROS 2 Lyrical + Modern Gazebo 10.7 物理引擎仿真与实车端（`main.py`）100% 共享同一套 `vision/`、`fsm/`、`net/` 与 `drivers/` 核心代码，仅通过 `configs/*.json` 切换相机几何标定与速度参数，杜绝仿真与实车代码分叉。

```mermaid
flowchart LR
  subgraph Sensors["输入与感知层 (drivers/ + net/)"]
    CAM["双摄采集 (drivers/camera.py)\n前摄 120° + 云台 150°"]
    IMU["200Hz IMU + 编码器\n(drivers/sensors.py)"]
    NET["5G 远控通信 (net/)\nUDP 19000 + TCP 19001/19002"]
  end

  subgraph Vision["室外抗干扰视觉层 (vision/)"]
    V1["蓝挡板三态锁\nblue_board.py"]
    V2["分侧相对白度循迹\nlane_tracker.py"]
    V3["2D 斑马线聚类\nzebra.py"]
    V4["横排三灯 + 时序差分\ntraffic_light.py"]
    V5["透视走廊双锥桶\ncones.py"]
    V6["4号区选位 + 扫码对齐\nparking.py / qr_align.py"]
    NPU["异步 NPU + HSV 双保险\nnpu_detector.py / npu_fallback.py"]
  end

  subgraph Core["决策与状态机层 (fsm/)"]
    FSM["6 阶段单向状态机\nrace_fsm.py"]
    WD["16s 停滞脱困看门狗\nstall_watchdog.py"]
  end

  subgraph Act["执行与监控层"]
    DRV["底盘/云台/非阻塞语音\nchassis.py / gimbal.py / audio.py"]
    BB["异步黑匣子 + 体检\nblackbox.py / health.py"]
  end

  CAM --> Vision
  NPU -. "超时 >80ms 自动降级" .-> V5
  NPU -. "超时 >80ms 自动降级" .-> V6
  Vision --> FSM
  IMU --> FSM
  NET --> FSM
  WD --> FSM
  FSM --> DRV
  FSM --> BB
```

### 8 条工程安全红线（`tests/audit_redlines.py` 自动 AST 校验）
1. 主循环零阻塞 `time.sleep`、零逐帧同步磁盘 I/O（黑匣子采用后台队列异步落盘）。
2. 全局唯一 `cv2.VideoCapture` 入口（`drivers/camera.py`），内置 `0.35s` USB 掉线陈旧帧急停与帧序号去重。
3. 底层舵机硬限幅 `±30°` 与 `dt` 归一化角速度限幅 `150°/s`（跨 20Hz / 50Hz 行为一致）。
4. 6 阶段单向状态机，发车前由 `config_launcher.py` 强制清零全部标志位并执行 5G 合规安检。
5. 视觉确认统一执行连续 `>= 3` 帧防抖；`STAGE_6_FINISH` 仅在云台产出新帧时执行微调，防止 50Hz 主循环引发舵机抖动。
6. 自主阶段停滞超 `16.0s` 强制脱困推进，规避赛规 `20s` 停滞判负。
7. 2 号切换区切自主后不可逆硬锁 5G 遥控指令，防止误触遥控被判 `+300s`。
8. 严格兼容 Python 3.8 语法（无高版本专属类型语法），确保老版本车端 Linux 直接运行。

---

## 2. 6 阶段单向流水线状态机

```mermaid
stateDiagram-v2
  [*] --> STAGE_0_REMOTE: 5G 20Hz UDP 遥控
  STAGE_0_REMOTE --> STAGE_1_LAUNCH: TCP 19001 切自主(不可逆硬锁遥控)
  STAGE_1_LAUNCH --> STAGE_2_ZEBRA: 蓝挡板插板->撤板(永久退役)
  STAGE_2_ZEBRA --> STAGE_3_TRAFFIC: 斑马线前刹停 10.3s + 非阻塞播报 + 云台抬头
  STAGE_3_TRAFFIC --> STAGE_4_CONES: 光电红灯->绿灯放行 + 云台回正
  STAGE_4_CONES --> STAGE_5_PARKING: 绕过 2/2 反色双锥桶(或双线索防漏计兜底)
  STAGE_5_PARKING --> STAGE_6_FINISH: 识别4号区空位 + 编码器定距入库(或超时兜底)
  STAGE_6_FINISH --> [*]: 切 1080P 低曝光高清扫码
```

### 关键防误判与防压线控制细节
- 斑马线起步保护：停满 `10.3s`（相对赛规 `10s` 预留 `+0.3s` 物理滑行与计时余量）起步后的前 `1.15s`，锁定 IMU 航向直行并屏蔽云台抬头扫地期红绿灯误检，杜绝阴天/暗光下将红跑道误判为红灯。
- 双锥桶动态锁向与出桶稳向：远景阶段允许随透视中心动态修正绕行侧，近距进入 `cone_avoid_full_y` 后锁定绕行方向防左右摇摆；绕过第 2 桶切入 `STAGE_5_PARKING` 时，叠加 Stanley IMU 航向阻尼，并在大偏航角（`|yaw_err| > 10°`）时自动限速防甩尾压白线。
- 紧邻双桶抢断机制：过第 1 桶后的平滑回正窗口内持续运行锥桶检测，一旦前方近距出现第 2 桶立刻打断回正切入避障，支持 `1.1m / 1.25m` 紧邻间距无碰撞通过。

---

## 3. 室外复杂光照视觉算法原理

针对室外操场正午强逆光、阴天低照度、半阴半阳斑驳树影、红/蓝双色塑胶跑道以及路边蓝帐篷/观众/看台干扰，所有视觉模块均采用曝光不变的相对特征与透视几何约束：

1. 蓝挡板三态发车锁（`vision/blue_board.py`）
   - 状态流转：`WAIT_BOARD -> BOARD_READY -> GO`（永久退役）。
   - 在 `STAGE_0_REMOTE` 驶向 2 号区途中按 `0.15s` 节流采样空跑道蓝占比，切自主瞬间取最近 15 帧滑动中位数标定背景基线（剔除裁判提前插板污染帧）。
2. 分侧相对白度循迹（`vision/lane_tracker.py`）
   - 将前摄扫描行拆分为左右半幅，分别计算 `min(R, G, B)` 相对白度，解决一侧树影压暗白线、另一侧阳光过曝导致的单边丢线问题。
   - 结合动态中心外扫起点、分行透视半宽与 `dt` 归一化 PD 微分限幅。
3. 曝光不变 2D 斑马线检测（`vision/zebra.py`）
   - 基于全局 + 局部邻域相对白度提取白条纹，通过 `cv2.minAreaRect` 进行 2D 旋转框共带聚类，取 75% 分位底边抗野点，兼容实拍倾斜视角与树影遮挡。
4. 横排三灯门架 + 驻车时序差分（`vision/traffic_light.py`）
   - 优先使用三圆共线几何聚类（`d/r ∈ [2.1, 5.5]`），未命中时回退 3:1 炭黑箱定位与走廊紧凑圆灯检测。
   - 归一化至 `64×64` 后计算无量纲 `Y + minor` 顶帽活性分，叠加自发光物理亮度下限守卫（`p98 / v_core >= 140`）与同盒中黄灯共模抑噪；红灯确认后锁存基线，通过 `ΔR` 骤降 + `ΔG` 骤升及泛白绿灯通道解决正午强光晒白绿灯假卡死问题。
5. 透视白线走廊门控的双锥桶与 4 号停车区（`vision/cones.py`、`vision/parking.py`）
   - 复用循迹器实测的多行透视白线 `row_edges`，将白线外侧的路边蓝帐篷、隔壁道锥桶与观众服色 100% 物理屏蔽。
   - 4 号停车区支持红/蓝双色跑道：红道采用实心纯蓝比值 + 接地铁律；蓝道利用三维几何规律，动态追踪蓝跑道上沿（地平线），仅统计凸出地平线以上的直立蓝挡板立面像素，解决“蓝底+蓝板”同色隐身问题。
6. 6 TOPS NPU 异步推理 + HSV 无感降级（`vision/npu_detector.py`、`vision/npu_fallback.py`）
   - 支持 `.rknn`（车端 NPU）与 `.onnx`（PC/仿真 CPU）后台守护线程异步推理（丢旧留新、零阻塞主循环）；单帧耗时超 `80ms` 或连续 2 帧异常自动永久切换纯 HSV 保底完赛。

---

## 4. 5G 远程驾驶通信与多重容错机制

- 20Hz UDP 两级断网看门狗（`net/udp_watchdog.py`）：`> 0.30s` 无新包自动按 `0.35x` 降速，`> 0.80s` 强制归零急停；自带 `seq` 单调递增过滤乱序旧包与 Token 鉴权。
- TCP 可靠切自主与自适应图传（`net/tcp_switch.py`、`net/video_stream.py`）：19001 端口负责 `SWITCH_AUTO` 与弱网切档；19002 端口采用长度前缀帧推流（`maxlen=1` 丢旧保新），弱网自动降档至 `<1Mbps` 保命档（`320×240@12fps`），且严格保护完赛 `qr_hd`（`1920×1080` 真硬件切换分辨率 + 自动低曝光）不被覆盖。
- 编码器断线兜底：4 号区定距入库同时运行物理时间上限保护，防止编码器掉线导致撞击末端挡板。

---

## 5. 双轨仿真平台与回归验收指标

### 主轨：8088 实时 3D 网页仿真 Pro（`sim/web_3d_server.py`）
- 60FPS Three.js 3D 视窗 + 双摄 OpenCV 真实渲染与 AR-HUD 叠加。
- 正交自由组合控制台：支持速度档（保底/冲刺）× 赛道底色（红/蓝）× 光照/极端故障（晴天/阴天/斜逆光强反光/晒白绿灯/红灯卡死）× 域随机化（斑驳树影/颠簸/桶形畸变/打滑）任意组合。

### 附轨：ROS 2 Lyrical + Modern Gazebo 10.7 物理闭环（`sim/build_gz_world.py`、`sim/ros2_bridge.py`、`sim/gz_referee.py`）
- 1:1 官方 1-2-3-4 物理赛道 SDF（支持 `sunny / glare / cloudy / sunset` 光照、树冠硬阴影、路边 3D 蓝帐篷、锥桶偏移 `--cone-jitter`、可移动 3D 蓝挡板）。
- 全程锁步 `/clock` 仿真时钟（`use_sim_time:=true`）+ `PosePublisher` 真值位姿自动裁判（严苛校验 `max|y| <= 0.435m` 防压白线）。

### V1.0.7 实测验收成绩

| 测试套件 | 结果 | 关键指标 |
|---|---|---|
| 8 条红线 AST 扫雷 | PASS | 0 处违规（核心源码 + 7 份 JSON） |
| 工程骨架单元测试 | 5/5 连续 PASS | 23/23 全过，消除 TCP 计数线程竞态 |
| 主轨 14 场魔鬼烤机 | 14/14 PASS | 保底 28.8~29.9s / 冲刺 23.0~23.4s，0 罚时 +5 扫码 |
| Modern Gazebo 6 场多变量矩阵 | 6/6 PASS | 晴天/强逆光/阴天/夕阳 + 左右挡板 + 偏移，max\|y\| <= 0.33m |
| 真实赛场实拍盲测 | 35/35 PASS | 横排三灯 17/17 + 斑马线/停车区 18/18（0.7x/1.0x/1.2x） |

---

## 6. 仿真建模边界与上实车现场标定指南

本仓库仿真车模采用 XT-NetRC 官方外形（`40cm × 30cm × 27cm`，轴距 `26cm`，轮周长 `25.0cm`）与塑胶跑道名义动力学参数（整车约 `3.5kg`，轮胎摩擦 `mu = 0.95`），未对电机转换效率/功率曲线、锂电池压降、转向拉杆机械虚位、真实镜头眩光与卷帘快门果冻效应做显式建模。

二次开发或部署至真实车体时，按以下 4 步即可完成现场闭环对齐（无需改动核心状态机代码）：

1. 云服与 5G 链路配置：运行 `python3 tools/sync_cloud_ip.py --ip <CLOUD_IP> --mode real --token <STRONG_TOKEN>` 替换占位 IP 与默认 Token，关闭 Wi-Fi 确认默认路由走 `wwan0 / usb0`，并使用 `iperf3` 实测上行带宽。
2. 机械归中与电机死区标定：实测直道机械中位填入 `control.servo_center`，实测电机最低不堵转起步车速微调速度下限与刹车滑行提前量，确认底盘下位机在 `speed=0` 时具备驻车保持能力（防操场微坡溜车）。
3. 相机手动曝光与几何行号标定：加装简易遮光罩，运行 `python3 tools/calibrate_v4l2_exposure.py` 锁死手动曝光与白平衡；根据实车静态画面在 `configs/*.json` 中微调 `camera.horizon_y`、`vision.zebra_stop_y` 与 `vision.cone_*_y` 标定行号。
4. 可选接入实车 YOLO 模型：在真实操场采集 200~300 张锥桶与蓝挡板图片训练轻量 YOLOv8n，导出 `.rknn`（车端 NPU）或 `.onnx`（PC 验证），填入 `vision.npu_model_path` 即可即插即用。
