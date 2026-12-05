# 阶段 1.2：官方 SDK 5 分钟拆解清单 & 2026 XT-NetRC 6 大接口映射表

> **用途**：
> 1. 已基于本地既有真实工程 `g5g-new`（13 个 C++/Python 源码文件）完成往届方案拆解与风险排查对照；
> 2. 加入官方 QQ 群 **`136310012`** 拿到 2026 小豚 **XT-NetRC** 出厂 SDK 后，按下方“5 分钟拆解命令”把真实底层接口直接填入第 3 节映射表，再对接进 `smartcar_2026/drivers/` 即可无缝跑通！

---

## 一、拿到官方 SDK 后的“5 分钟快速摸底”命令（对齐《速查手册》第 7.3 节）

在 Ubuntu / 车端终端进入官方 SDK 目录后，依次执行以下 5 条命令：

```bash
# 1. 看顶层目录与构建入口（CMakeLists.txt / Makefile / ROS launch / Python 入口）
ls -la && find . -maxdepth 2 -name "Makefile" -o -name "CMakeLists.txt" -o -name "*.launch*"

# 2. 找摄像头与视频采集接口（确认是否使用 V4L2 / OpenCV / ROS image topic）
grep -rnE "VideoCapture|/dev/video|v4l2|image_raw" . | head -n 30

# 3. 找底盘油门与转向舵机下发接口（串口协议 / PWM / ROS /cmd_vel）
grep -rnE "cmd_vel|serial|ttyUSB|ttyACM|pwm|servo|motor|throttle" . | head -n 30

# 4. 找 200Hz IMU、编码器、二自由度云台与语音播报接口
grep -rnE "imu|odom|encoder|gimbal|pitch|yaw|aplay|wav|sound" . | head -n 30

# 5. 找 6 TOPS NPU (RKNN) 模型加载与推理示例
grep -rnE "rknn|RKNNLite|yolo|npu" . | head -n 30
```

---

## 二、本地既有工程 `g5g-new` 拆解复盘（已规避的 5 个历史大坑）

已拆解 `室外5G无人车_学习资料/第二阶段实操_第6至10周/第9周_真实工程拆解/g5g-new/`，并在 `smartcar_2026` 新骨架中全部重构修复：

| 往届 `g5g-new` 文件 | 原有功能 | 拆解揪出的高危隐患 | `smartcar_2026` 重构位置 |
| :--- | :--- | :--- | :--- |
| `qudong.cpp` | `Set_dian`/`Set_duo`/`PID` 底盘驱动 | 树莓派 `pigpio` 强耦合，缺少配置化限幅 | `drivers/chassis.py`（底层 `set_steer` 强制 `clip`） |
| `bule_card.cpp` | 蓝色挡板发车检测 | 缺少空跑道底噪 `bg_ratio` 标定与 3 帧防抖 | `vision/blue_board.py`（三态锁 + 退役锁） |
| `paodao.cpp` / `line.cpp` | 跑道巡线 | 全局标志位散落（曾出现 `Banma_finish` 未清零跳过任务！） | `vision/lane_tracker.py` + `fsm/race_fsm.py` (`audit_initial_flags`) |
| `crossroad.cpp` / `yuyin.cpp` | 斑马线与 OpenAL 语音 | 易阻塞主循环，未与 20s 停滞看门狗联动 | `vision/zebra.py` + `drivers/audio.py` (`Popen` 非阻塞) |
| `red_cone.cpp` / `yellow_edges.cpp` / `yolo.py` | 锥桶/黄线/YOLO | 未适配 2026 8cm 反色双桶及 NPU 超时自动切 HSV 兜底 | `vision/cones.py` + `vision/parking.py` + `vision/npu_fallback.py` |

---

## 三、2026 XT-NetRC 官方 6 大底层接口映射表（阶段 1 预建 -> 阶段 2 实车填空）

| 序号 | `smartcar_2026` 抽象模块 | 官方 SDK 对应文件 / 话题 / 命令（拿到官方 SDK 后填写） | 阶段 2 实测验收值 |
| :--- | :--- | :--- | :--- |
| **1** | `drivers/camera.py` 双摄与曝光 | 前摄：`/dev/cam_front`（`KERNELS=待填`）<br>云台摄：`/dev/cam_gimbal`（`KERNELS=待填`） | 手动曝光有效区间：`待填`<br>视场角实测：`120° / 150° 待核实` |
| **2** | `drivers/chassis.py` 250W 无刷电调 | 协议：`串口 / ROS /cmd_vel（待填）` | 停止中值=`待填` / 慢档=`待填` / 快档=`待填` / 刹车=`待填` |
| **3** | `drivers/chassis.py` 转向舵机 | 协议：`待填` | 跑直中值 `servo_center=待填`<br>安全限幅 `±servo_limit_deg=待填` |
| **4** | `drivers/sensors.py` 200Hz IMU + 编码器 | 串口/话题：`/dev/imu_port`（`待填`） | 每圈脉冲 `pulses_per_rev=待填`<br>轮胎周长 `wheel_circumference_cm=待填`（推车2m反算） |
| **5** | `drivers/gimbal.py` 云台 & `drivers/audio.py` 语音 | 云台接口：`待填`<br>语音：`aplay -q assets/cheer.wav` | 抬头角 `TRAFFIC_PITCH_UP=待填`<br>扫码俯角 `QR_PITCH=待填`；3米外实测清晰度=`待填` |
| **6** | `net/` 中国电信 5G 模组 & FRP | 网卡名：`wwan0 / usb0（待填）`<br>APN：`ctnet`；云服 IP：`当前模拟 203.0.113.10` | 电信 5G `iperf3` 上行=`待填 Mbps`<br>图传端到端延迟=`待填 ms (<200ms)` |

---

## 四、待在官方 QQ 群 `136310012` 同步核实的 2 项关键事项

- [ ] **规则 2.2.2 模糊条款**：确认本年度赛场是否真实布设“2 号区后 45° 二维码”及具体触发要求（若需要，在 `drivers/gimbal.py` 新增 `ZONE2_QR_PITCH` 预设角即可）。
- [ ] **车宽口径冲突**：确认 2026 XT-NetRC 实车外廓宽度是接近 `19cm` 还是 `30cm`（阶段 2 到车第一时间卷尺实测）。
