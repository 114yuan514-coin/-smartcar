#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 1 零硬件端到端工程骨架自检（可在 Ubuntu 虚拟机或任意 Python 3.8+ 环境一键运行）
验证：
  1. 三套场景 JSON (sunny/cloudy/glare) 全部通过 config_launcher 安检门；
  2. 舵机底层 set_steer() 强限幅保护（红线 3）；
  3. 20Hz UDP 两级看门狗（0.3s 降速 / 0.8s 急停归 0）与不可逆遥控硬锁（红线 7）；
  4. 6 阶段单向流水线状态机完整推进 + 初始标志清零核验（红线 6）；
  5. 全程停滞看门狗：豁免阶段不误触、自主停超 16.0s 强制脱困（防 20s 判负）；
  6. 6 TOPS NPU 超耗时自动降级 HSV 双保险。
"""

import json
import os
import socket
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import cv2
import numpy as np

from config_launcher import validate_config
from drivers.camera import DualCameraManager, _LatestFrameCamera
from drivers.chassis import ChassisDriver
from drivers.gimbal import GimbalDriver
from drivers.sensors import ImuEncoderSensors
from fsm import RacePipelineFSM, StallWatchdog
from net.tcp_switch import TcpAutoSwitchServer
from net.udp_watchdog import UdpRemoteReceiver
from net.video_stream import AdaptiveVideoStreamer, recv_frame
from utils.blackbox import LiteBlackbox
from utils.health import audit_5g_compliance, probe_runtime_network_state
from vision.lane_tracker import LaneTrackerPD
from vision.npu_fallback import NpuHsvDualInsurance


def load_cfg(name: str) -> dict:
    with open(os.path.join(PROJECT_ROOT, "configs", name), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 78)
    print("【smartcar_2026 阶段 1 工程骨架闭环自检】")

    # 1. 验证三套 JSON 配置
    for fn in ("config_sunny.json", "config_cloudy.json", "config_glare.json"):
        cfg = load_cfg(fn)
        errs, _, _, _ = validate_config(cfg, project_root=PROJECT_ROOT, strict_real_cloud=False)
        assert not errs, f"{fn} 安检失败: {errs}"
    print("  [1/23 PASS] 3 套场景 JSON (sunny/cloudy/glare) 安检全部通过 (电信5G + 模拟IP)")

    cfg = load_cfg("config_sunny.json")

    # 2. 验证红线 3：舵机底层限幅
    chassis = ChassisDriver(cfg, sim_mode=True)
    clamped_hi = chassis.set_steer(99.0)
    clamped_lo = chassis.set_steer(-88.0)
    assert clamped_hi == 30.0 and clamped_lo == -30.0
    print(f"  [2/23 PASS] 舵机底层强限幅生效: +99°->{clamped_hi}°, -88°->{clamped_lo}°")

    # 3. 验证 UDP 两级看门狗 + 不可逆硬锁
    rx = UdpRemoteReceiver(slow_sec=0.30, stop_sec=0.80, slow_scale=0.35)
    ok, _ = rx.ingest_packet("1,1.2,10.0", now_t=100.0)
    assert ok
    assert rx.evaluate_command(now_t=100.10)[0] == "NORMAL"
    assert rx.evaluate_command(now_t=100.40)[0] == "WATCHDOG_L1"
    st2, v2, a2, _ = rx.evaluate_command(now_t=100.85)
    assert st2 == "WATCHDOG_L2" and v2 == 0.0 and a2 == 0.0
    rx.lock_remote_permanently()
    ok_after, reason = rx.ingest_packet("2,1.4,-10.0", now_t=101.0)
    assert (not ok_after) and reason == "LOCKED_BLOCKED"
    print("  [3/23 PASS] UDP 两级看门狗 (0.3s降速/0.8s急停) + 不可逆硬锁校验通过")

    # 4. 验证 6 阶段单向状态机 + 编码器定距 90cm 入库
    fsm = RacePipelineFSM(cfg)
    assert fsm.audit_initial_flags() == []
    assert fsm.stage == "STAGE_0_REMOTE"
    assert fsm.switch_remote_to_auto() is True and fsm.stage == "STAGE_1_LAUNCH"

    fsm.step_auto(None, None, now_t=1.0, sim_events={"board_gone": True})
    assert fsm.stage == "STAGE_2_ZEBRA" and fsm.launch_done

    act_z1 = fsm.step_auto(None, None, now_t=2.0, sim_events={"zebra_at_stop_line": True})
    assert act_z1["play_voice"] is True and act_z1["speed"] == 0.0
    act_z2 = fsm.step_auto(None, None, now_t=2.0 + float(cfg["vision"]["zebra_stop_sec"]) + 0.05)  # 非阻塞停满 zebra_stop_sec
    assert fsm.stage == "STAGE_3_TRAFFIC" and fsm.zebra_done and act_z2["gimbal_pose"] == "TRAFFIC_UP"

    act_tl = fsm.step_auto(None, None, now_t=18.0, sim_events={"green_light": True})
    assert fsm.stage == "STAGE_4_CONES" and fsm.traffic_done and act_tl["gimbal_pose"] == "DRIVE"

    fsm.step_auto(None, None, now_t=20.0, sim_events={"cone_passed": True})
    assert fsm.stage == "STAGE_4_CONES" and fsm.cones_passed == 1
    fsm.step_auto(None, None, now_t=22.0, sim_events={"cone_passed": True})
    assert fsm.stage == "STAGE_5_PARKING" and fsm.cones_done

    sensors = ImuEncoderSensors(cfg, sim_mode=True)
    act_p1 = fsm.step_auto(None, None, now_t=25.0, sim_events={"parking_entry": True, "slot": "RIGHT"})
    assert act_p1["reset_encoder"] is True
    sensors.reset_encoder_trip()
    target_cm = float(cfg["parking"]["target_depth_cm"])
    pulses_needed = int(round(target_cm / float(cfg["parking"]["wheel_circumference_cm"]) * int(cfg["parking"]["pulses_per_rev"])))
    sensors.add_sim_pulses(pulses_needed)  # 严格按配置 target_depth_cm 注入编码器脉冲
    dist_cm = sensors.read_trip_distance_cm()
    act_p2 = fsm.step_auto(None, None, trip_distance_cm=dist_cm, now_t=27.0)
    assert fsm.stage == "STAGE_6_FINISH" and act_p2["enter_finish_qr"] is True
    print(f"  [4/23 PASS] 6 阶段单向状态机全流程完赛 (编码器定距={dist_cm:.1f}cm -> FINISH 一键高清扫码)")

    # 5. 验证防 20s 停滞判负看门狗
    wd = StallWatchdog(max_auto_stop_sec=16.0, remote_warn_sec=10.0)
    assert wd.check(0.0, "STAGE_1_LAUNCH", now_t=0.0)[0] == "OK"
    assert wd.check(0.0, "STAGE_1_LAUNCH", now_t=30.0)[0] == "OK"  # 豁免等待蓝挡板
    assert wd.check(0.0, "STAGE_3_TRAFFIC", now_t=10.0)[0] == "OK"
    assert wd.check(0.0, "STAGE_3_TRAFFIC", now_t=26.1)[0] == "FORCE_ESCAPE"
    print("  [5/23 PASS] 全程停滞看门狗校验通过（豁免等板/完赛，自主停 16s 强制脱困防 20s 判负）")

    # 6. 验证 NPU -> HSV 双保险降级
    dual = NpuHsvDualInsurance(cfg)
    m1, _, fell1 = dual.select_output(True, 24.0, 255, 256)
    m2, _, fell2 = dual.select_output(True, 120.0, 250, 251)
    m3, _, fell3 = dual.select_output(False, 140.0, None, 248)
    assert m1 == "AI_NPU" and not fell1
    assert m2 == "AI_NPU_TEMP_HSV" and not fell2
    assert m3 == "HSV_FALLBACK" and fell3
    print("  [6/23 PASS] 6 TOPS NPU 连续 2 帧超耗时/异常自动切 HSV 双保险校验通过")

    # 7. 验证跨频率 dt 归一化舵机角速度限幅（20Hz 与 50Hz 等效 150°/s 一致）
    fsm_20hz = RacePipelineFSM(cfg)
    fsm_50hz = RacePipelineFSM(cfg)
    s20 = fsm_20hz._smooth_steer(30.0, dt=0.05)
    s50 = fsm_50hz._smooth_steer(30.0, dt=0.02)
    assert abs(s20 - 7.5) < 1e-6 and abs(s50 - 3.0) < 1e-6, f"dt限幅异常: s20={s20}, s50={s50}"
    print(f"  [7/23 PASS] 舵机角速度限幅跨频率一致: 20Hz={s20:.1f}°/帧, 50Hz={s50:.1f}°/帧 (均为 150°/s)")

    # 8. 验证 16s 停滞统一脱困逻辑（实车 main.py 与仿真共用 handle_stall_escape，杜绝红绿灯原地重刹）
    fsm_esc = RacePipelineFSM(cfg)
    fsm_esc.switch_remote_to_auto()
    fsm_esc.step_auto(None, None, now_t=1.0, sim_events={"board_gone": True})
    fsm_esc.step_auto(None, None, now_t=2.0, sim_events={"zebra_at_stop_line": True})
    fsm_esc.step_auto(None, None, now_t=12.5)
    assert fsm_esc.stage == "STAGE_3_TRAFFIC"
    esc_act = fsm_esc.handle_stall_escape(now_t=30.0)
    assert fsm_esc.stage == "STAGE_4_CONES" and fsm_esc.traffic_done
    assert esc_act["gimbal_pose"] == "DRIVE" and esc_act["speed"] > 0.0
    print(f"  [8/23 PASS] 统一 16s 停滞脱困校验通过: STAGE_3_TRAFFIC -> {fsm_esc.stage}, gimbal={esc_act['gimbal_pose']}")

    # 9. 验证摄像头 USB 掉线陈旧帧超时保护与帧序号去重
    cam = _LatestFrameCamera("/dev/cam_front", 640, 480, 30, False, -7, sim_mode=False, stale_timeout_sec=0.35)
    f0, seq0, _, stale0 = cam.read_with_meta(now_t=10.0)
    assert f0 is None and seq0 == 0 and stale0 is True
    cam.inject_test_frame([1, 2, 3], now_t=10.0)
    f1, seq1, age1, stale1 = cam.read_with_meta(now_t=10.10)
    assert f1 == [1, 2, 3] and seq1 == 1 and age1 < 0.2 and stale1 is False
    f2, seq2, age2, stale2 = cam.read_with_meta(now_t=10.50)
    assert f2 is None and seq2 == 1 and age2 > 0.35 and stale2 is True
    print("  [9/23 PASS] 摄像头 USB 掉线陈旧帧超时保护 (>0.35s 返回 None) 与帧序号去重校验通过")

    # 10. 验证 5G 实时合规检查拒绝 Wi-Fi 开启与未实测真车态
    ok_wifi, _ = audit_5g_compliance(wifi_on=True, default_dev="wwan0", target_ip="1.2.3.4", cloud_ip_mode="real")
    ok_wlan, _ = audit_5g_compliance(wifi_on=False, default_dev="wlan0", target_ip="1.2.3.4", cloud_ip_mode="real")
    ok_noprobed, _ = audit_5g_compliance(wifi_on=None, default_dev="wwan0", target_ip="1.2.3.4", cloud_ip_mode="real", require_live_probe=True)
    ok_real5g, _ = audit_5g_compliance(wifi_on=False, default_dev="wwan0", target_ip="1.2.3.4", cloud_ip_mode="real", require_live_probe=True)
    probe_res = probe_runtime_network_state("203.0.113.10")
    assert (not ok_wifi) and (not ok_wlan) and (not ok_noprobed) and ok_real5g
    assert isinstance(probe_res, dict) and "probed" in probe_res and "wifi_on" in probe_res
    print(f"  [10/23 PASS] 5G 合规硬拦截 (Wi-Fi/wlan0/未实测) + 本机网卡探测接口校验通过 ({probe_res['os']})")

    # 11. 验证 5G TCP 图传真推流回环 + maxlen=1 丢旧帧保新帧
    streamer = AdaptiveVideoStreamer(cfg, bind_ip="127.0.0.1", bind_port=0)
    streamer.start()
    try:
        assert streamer.bound_port > 0
        test_img = np.full((480, 640, 3), (60, 80, 170), dtype=np.uint8)
        cv2.line(test_img, (160, 240), (160, 479), (250, 250, 250), 10)
        with socket.create_connection(("127.0.0.1", streamer.bound_port), timeout=2.0) as cli:
            pushed = streamer.push_frame(test_img, force=True)
            assert pushed is not None and len(pushed) > 200
            rx_jpg = recv_frame(cli, timeout=2.0)
            t_wait = time.monotonic()
            while streamer.tx_frames < 1 and (time.monotonic() - t_wait) < 0.2:
                time.sleep(0.005)
            assert rx_jpg == pushed and streamer.tx_frames >= 1
            decoded = cv2.imdecode(np.frombuffer(rx_jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None and decoded.shape[:2] == (360, 480)
    finally:
        streamer.stop()
    print(f"  [11/23 PASS] 5G TCP 长度前缀图传真实回环收发通过 (480x360 JPEG={len(pushed)}B)")

    # 12. 验证 DualCameraManager 真 1080P 硬件分辨率动态切换（绝非 640x480 假插值）
    cams = DualCameraManager(cfg, sim_mode=True)
    assert cams.open_all()
    f_std = cams.gimbal.read()
    assert f_std.shape == (480, 640, 3)
    qr_prof = cfg["network"]["video_profiles"]["qr_hd"]
    cams.set_gimbal_resolution(int(qr_prof["width"]), int(qr_prof["height"]))
    f_hd = cams.gimbal.read()
    cams.close_all()
    assert f_hd.shape == (1080, 1920, 3), f"1080P 切分辨率失败: {f_hd.shape}"
    print(f"  [12/23 PASS] 云台副摄真 1920x1080 分辨率切换生效: {f_std.shape} -> {f_hd.shape}")

    # 13. 验证斑驳树影（左半阳光 / 右半深影 0.42x）下分侧相对白度循迹抗偏航
    lane = LaneTrackerPD(cfg)
    dappled = np.zeros((480, 640, 3), dtype=np.uint8)
    dappled[0:215, :] = (210, 200, 190)
    dappled[215:480, 0:320] = (55, 65, 165)
    dappled[215:480, 320:640] = (23, 27, 69)  # 右半深树影 0.42x
    cv2.line(dappled, (160, 240), (160, 479), (245, 245, 245), 10)
    cv2.line(dappled, (480, 240), (480, 479), (108, 108, 108), 10)  # 右白线被树影压暗到 108！
    res_d = lane.process_frame(dappled, dt=0.05)
    assert res_d["valid"] and res_d["mode"] == "BOTH" and abs(res_d["error"]) < 12.0, f"半阴半阳树影循迹失效: {res_d}"
    print(f"  [13/23 PASS] 斑驳树影(左阳/右深影0.42x)分侧相对白度循迹通过 (mode={res_d['mode']}, err={res_d['error']:+.1f}px)")

    # 14. 验证 4 号停车区最后入库段白线遮挡时 IMU 航向锁定纠偏
    fsm_imu = RacePipelineFSM(cfg)
    fsm_imu.stage_idx = 5  # STAGE_5_PARKING
    fsm_imu.parking_target_slot = "RIGHT"
    fsm_imu.parking_depth_started = True
    fsm_imu.parking_lock_yaw_deg = 0.0
    blank_dark = np.zeros((480, 640, 3), dtype=np.uint8)
    act_imu = fsm_imu.step_auto(blank_dark, None, trip_distance_cm=30.0, now_t=40.0, dt=0.05, yaw_deg=8.0)
    assert act_imu["steer"] < -3.0 and act_imu["speed"] > 0.0, f"IMU航向锁未生效: {act_imu}"
    print(f"  [14/23 PASS] 4号停车区白线遮挡 IMU 航向锁生效 (偏航+8.0° -> 纠偏舵角 {act_imu['steer']:+.2f}°)")

    # 15. 验证红绿灯三段式逼近：远距高速 + 近距灯间距前瞻减速 + 首帧红灯即时预制动
    fsm_tl = RacePipelineFSM(cfg)
    fsm_tl.stage_idx = 3  # STAGE_3_TRAFFIC
    road_f = np.full((480, 640, 3), (55, 65, 165), dtype=np.uint8)
    road_f[0:215, :] = (210, 200, 190)
    cv2.line(road_f, (160, 240), (160, 479), (245, 245, 245), 10)
    cv2.line(road_f, (480, 240), (480, 479), (245, 245, 245), 10)
    # 模拟首帧红灯 (red_streak==1 尚未满3帧) -> 立即预制动到 <=0.55m/s（但不锁死 RED_CONFIRMED）
    orig_tl_upd = fsm_tl.traffic.update
    fsm_tl.traffic.update = lambda f, now_t=None: {"phase": "WAIT_RED", "go": False, "reason": "", "lamp_span_px": 140.0, "red_streak": 0}
    act_near = fsm_tl.step_auto(road_f, road_f, now_t=10.0, dt=0.05)
    fsm_tl.traffic.update = lambda f, now_t=None: {"phase": "WAIT_RED", "go": False, "reason": "", "lamp_span_px": 150.0, "red_streak": 1}
    act_pre = fsm_tl.step_auto(road_f, road_f, now_t=10.05, dt=0.05)
    fsm_tl.traffic.update = orig_tl_upd
    assert act_near["speed"] < float(cfg["control"]["speed_traffic_approach"]), f"近距灯间距前瞻减速未生效: {act_near}"
    assert act_pre["speed"] <= float(cfg["control"]["speed_traffic_prebrake"]) + 1e-6 and act_pre["speed"] < act_near["speed"], f"首帧红灯预制动未生效: {act_pre}"
    print(f"  [15/23 PASS] 红绿灯三段逼近生效: 近距降速={act_near['speed']:.2f}m/s -> 首帧见红预制动={act_pre['speed']:.2f}m/s")

    # 16. 验证 STAGE_6_FINISH 区分 LEFT/RIGHT 独立云台扫码预设角 + 过曝自降曝微调
    gmb = GimbalDriver(cfg, sim_mode=True)
    yl, pl = gmb.pose_qr_scan("LEFT")
    yr, pr = gmb.pose_qr_scan("RIGHT")
    assert yl < 0.0 and yr > 0.0 and pl <= -15.0 and pr <= -15.0, f"左右车位扫码角未区分: L=({yl},{pl}) R=({yr},{pr})"
    fsm_qr = RacePipelineFSM(cfg)
    fsm_qr.stage_idx = 6  # STAGE_6_FINISH
    fsm_qr.parking_target_slot = "LEFT"
    fsm_qr.finish_actions_done = True
    overexp_img = np.full((480, 640, 3), 250, dtype=np.uint8)
    act_qr = fsm_qr.step_auto(road_f, overexp_img, now_t=50.0, dt=0.05)
    assert act_qr["speed"] == 0.0 and act_qr["steer"] == 0.0 and act_qr["qr_slot"] == "LEFT" and act_qr["qr_exposure_step"], f"FINISH扫码微调/降曝异常: {act_qr}"
    print(f"  [16/23 PASS] 4号区左右独立扫码角生效 (LEFT={yl:+.1f}°, RIGHT={yr:+.1f}°) + 过曝自降曝触发通过")

    # 17. 验证紧邻双锥桶在回正窗口内立即打断回正 + NPU/HSV 主链路真实接入
    fsm_cn = RacePipelineFSM(cfg)
    fsm_cn.stage_idx = 4  # STAGE_4_CONES
    fsm_cn.cones_passed = 1
    fsm_cn.cone_recover_until_t = 10.22  # 正处于回正窗口内
    # 注入模拟 NPU 检测框（右侧近距第 2 桶）验证立即打断回正并向左绕行
    fsm_cn.npu_detector.attach_mock_provider(lambda f: (True, 18.0, [(340, 270, 390, 325)], []))
    act_cn = fsm_cn.step_auto(road_f, None, now_t=10.05, dt=0.05)
    assert fsm_cn.cone_recover_until_t == 0.0 and fsm_cn.cone_in_avoid and act_cn["steer"] < -1.0, f"紧邻双桶未打断回正或NPU未生效: {act_cn}"
    print(f"  [17/23 PASS] 紧邻双桶回正窗口即时打断 + NPU框主链路接入生效 (steer={act_cn['steer']:+.2f}°)")

    # 18. 验证蓝挡板 15 帧安全滑动窗口中位数标定（剔除已插板帧防污染基线）+ V4L2 曝光映射
    fsm_bg = RacePipelineFSM(cfg)
    empty_red = np.full((480, 640, 3), (55, 65, 165), dtype=np.uint8)
    full_blue = np.full((480, 640, 3), (235, 95, 15), dtype=np.uint8)
    for _ in range(10):
        fsm_bg.sample_blue_board_bg(empty_red)
    # 故意混入 5 帧已插蓝挡板画面，验证被安全过滤不污染背景中位数！
    for _ in range(5):
        fsm_bg.sample_blue_board_bg(full_blue)
    fsm_bg.switch_remote_to_auto()
    assert fsm_bg.blue_board.bg_ratio < 0.05 and fsm_bg.blue_board.off_thresh <= 0.12, f"蓝挡板背景基线被插板帧污染: bg={fsm_bg.blue_board.bg_ratio}"
    cams_v = DualCameraManager(cfg, sim_mode=True)
    exp_res = cams_v.set_qr_low_exposure(-8)
    assert exp_res.get("verified") and exp_res.get("target_abs", 0) > 0, f"V4L2曝光转换信息异常: {exp_res}"
    print(f"  [18/23 PASS] 蓝挡板15帧滑动中位数防污染标定通过 (bg={fsm_bg.blue_board.bg_ratio:.3f}) + V4L2曝光映射生效 (abs={exp_res['target_abs']})")

    # 19. 验证 V1.0.3 UDP 断线重连序号自动恢复 + 公网 Token 鉴权 + TCP 远程切档
    rx_auth = UdpRemoteReceiver(slow_sec=0.30, stop_sec=0.80, auth_token="sec_tok")
    assert rx_auth.ingest_packet("10,1.0,5.0", now_t=10.0) == (False, "UNAUTHORIZED")
    assert rx_auth.ingest_packet("50,1.0,5.0,sec_tok", now_t=10.0) == (True, "OK")
    assert rx_auth.ingest_packet("1,0.8,2.0,sec_tok", now_t=10.1) == (False, "OUT_OF_ORDER")
    # 模拟远控端崩溃断联 >=0.80s 后重启，新进程从 seq=1 重发必须被自动恢复接收！
    assert rx_auth.ingest_packet("1,0.8,2.0,sec_tok", now_t=11.0) == (True, "OK")
    assert rx_auth.reconnected_sessions == 1
    prof_holder = {"p": None}
    sw_auth = TcpAutoSwitchServer(auth_token="sec_tok", on_video_profile=lambda p: prof_holder.__setitem__("p", p))
    assert sw_auth._handle_command("SWITCH_AUTO") == b"ERR_UNAUTHORIZED\n"
    assert sw_auth._handle_command("VIDEO_PROFILE:remote_survival:sec_tok") == b"ACK_VIDEO_PROFILE:remote_survival\n"
    assert prof_holder["p"] == "remote_survival"
    assert sw_auth._handle_command("SWITCH_AUTO:sec_tok") == b"ACK_SWITCH_AUTO\n"
    print("  [19/23 PASS] UDP断线重连防丢包 + 公网Token鉴权 + TCP远程切图传档位校验通过")

    # 20. 验证 V1.0.3 弱网连续丢帧自动降档 remote_survival（且绝不覆盖 qr_hd）
    vs_adapt = AdaptiveVideoStreamer(cfg)
    assert vs_adapt.active_profile_name == "remote_std"
    for i in range(10):
        vs_adapt.push_frame(road_f, now_t=100.0 + i * 0.1, force=True)
    assert vs_adapt.active_profile_name == "remote_survival" and vs_adapt.auto_downgraded is True
    vs_adapt.set_profile("qr_hd")
    for i in range(10):
        vs_adapt.push_frame(road_f, now_t=200.0 + i * 0.5, force=True)
    assert vs_adapt.active_profile_name == "qr_hd", "弱网降档不得覆盖 qr_hd 高清扫码档！"
    print("  [20/23 PASS] 5G图传弱网自动降档 remote_survival 生效，且严格保护 qr_hd 不被覆盖")

    # 21. 验证 V1.0.3 停车区编码器断线物理超时兜底（防死等撞底板）
    fsm_pto = RacePipelineFSM(cfg)
    fsm_pto.stage_idx = 5  # STAGE_5_PARKING
    fsm_pto.step_auto(road_f, None, trip_distance_cm=0.0, now_t=10.0, sim_events={"parking_entry": True, "slot": "LEFT"})
    # 编码器故障一直返回 0.0cm，超过物理最大超时后必须自动刹停并进入 STAGE_6_FINISH！
    act_to = fsm_pto.step_auto(road_f, None, trip_distance_cm=0.0, now_t=14.0, dt=0.05)
    assert fsm_pto.stage == "STAGE_6_FINISH" and fsm_pto.parking_depth_timeout_fallback is True and act_to["enter_finish_qr"]
    print("  [21/23 PASS] 停车区编码器断线物理超时兜底生效 -> 自动刹停安全进入 STAGE_6_FINISH")

    # 22. 验证 V1.0.3 遥控段舵机角速度限幅 + 蓝挡板 0.15s 节流采样拉宽历史窗
    fsm_rem = RacePipelineFSM(cfg)
    s_lim1 = fsm_rem.smooth_remote_steer(30.0, dt=0.02)
    assert 0.0 < s_lim1 <= 3.5, f"遥控段舵机角速度限幅未生效: {s_lim1}"
    # 50Hz 连续喂 10 帧仅跨越 0.18s，按 0.15s 节流仅收录 2 帧（避免 0.3s 顶满 15 帧窗口）
    for k in range(10):
        fsm_rem.sample_blue_board_bg(empty_red, now_t=1.0 + k * 0.02)
    assert len(fsm_rem.blue_board._bg_samples) == 2, f"蓝挡板节流采样异常: {len(fsm_rem.blue_board._bg_samples)}"
    print(f"  [22/23 PASS] 遥控段舵机限幅生效 (0.02s步长={s_lim1:+.2f}°) + 蓝挡板节流采样防窗口压缩通过")

    # 23. 验证 V1.0.3 异步黑匣子落盘 + YOLOv8 NPU 后处理 + sync_cloud_ip 预演
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        bb = LiteBlackbox(log_dir=td, async_io=True)
        _, sp = bb.log_event("STAGE_2_ZEBRA", "TEST_ASYNC", "异步落盘测试", frame=road_f, tag="unit")
        bb.close()
        assert os.path.isfile(bb.log_path) and sp is not None and os.path.isfile(sp)
    # 构造标准 YOLOv8 (1, 6, 2) 模拟输出：1 个锥桶 (cls 0) + 1 个蓝挡板 (cls 1)
    dummy_out = np.zeros((1, 6, 2), dtype=np.float32)
    dummy_out[0, :, 0] = [320.0, 320.0, 40.0, 50.0, 0.90, 0.05]
    dummy_out[0, :, 1] = [200.0, 260.0, 80.0, 90.0, 0.05, 0.88]
    c_b, b_b = fsm_rem.npu_detector._postprocess_yolo(dummy_out, scale=1.0, pad_x=0, pad_y=0, orig_w=640, orig_h=480)
    assert len(c_b) == 1 and len(b_b) == 1, f"YOLO后处理异常: cones={c_b}, boards={b_b}"
    print("  [23/23 PASS] 异步黑匣子零阻塞落盘 + YOLOv8 NPU后处理校验通过")

    print("=" * 78)
    print("ALL 23/23 CHECKS PASSED! 阶段 1 工程骨架与 V1.0.3 实车加固特性全部达标！")
    print("=" * 78)


if __name__ == "__main__":
    main()
