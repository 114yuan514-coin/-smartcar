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
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config_launcher import validate_config
from drivers.chassis import ChassisDriver
from drivers.sensors import ImuEncoderSensors
from fsm import RacePipelineFSM, StallWatchdog
from net.udp_watchdog import UdpRemoteReceiver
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
    print("  [1/6 PASS] 3 套场景 JSON (sunny/cloudy/glare) 安检全部通过 (电信5G + 模拟IP)")

    cfg = load_cfg("config_sunny.json")

    # 2. 验证红线 3：舵机底层限幅
    chassis = ChassisDriver(cfg, sim_mode=True)
    clamped_hi = chassis.set_steer(99.0)
    clamped_lo = chassis.set_steer(-88.0)
    assert clamped_hi == 30.0 and clamped_lo == -30.0
    print(f"  [2/6 PASS] 舵机底层强限幅生效: +99°->{clamped_hi}°, -88°->{clamped_lo}°")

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
    print("  [3/6 PASS] UDP 两级看门狗 (0.3s降速/0.8s急停) + 不可逆硬锁校验通过")

    # 4. 验证 6 阶段单向状态机 + 编码器定距 90cm 入库
    fsm = RacePipelineFSM(cfg)
    assert fsm.audit_initial_flags() == []
    assert fsm.stage == "STAGE_0_REMOTE"
    assert fsm.switch_remote_to_auto() is True and fsm.stage == "STAGE_1_LAUNCH"

    fsm.step_auto(None, None, now_t=1.0, sim_events={"board_gone": True})
    assert fsm.stage == "STAGE_2_ZEBRA" and fsm.launch_done

    act_z1 = fsm.step_auto(None, None, now_t=2.0, sim_events={"zebra_at_stop_line": True})
    assert act_z1["play_voice"] is True and act_z1["speed"] == 0.0
    act_z2 = fsm.step_auto(None, None, now_t=12.1)  # 非阻塞满 10.1s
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
    print(f"  [4/6 PASS] 6 阶段单向状态机全流程完赛 (编码器定距={dist_cm:.1f}cm -> FINISH 一键高清扫码)")

    # 5. 验证防 20s 停滞判负看门狗
    wd = StallWatchdog(max_auto_stop_sec=16.0, remote_warn_sec=10.0)
    assert wd.check(0.0, "STAGE_1_LAUNCH", now_t=0.0)[0] == "OK"
    assert wd.check(0.0, "STAGE_1_LAUNCH", now_t=30.0)[0] == "OK"  # 豁免等待蓝挡板
    assert wd.check(0.0, "STAGE_3_TRAFFIC", now_t=10.0)[0] == "OK"
    assert wd.check(0.0, "STAGE_3_TRAFFIC", now_t=26.1)[0] == "FORCE_ESCAPE"
    print("  [5/6 PASS] 全程停滞看门狗校验通过（豁免等板/完赛，自主停 16s 强制脱困防 20s 判负）")

    # 6. 验证 NPU -> HSV 双保险降级
    dual = NpuHsvDualInsurance(cfg)
    m1, _, fell1 = dual.select_output(True, 24.0, 255, 256)
    m2, _, fell2 = dual.select_output(True, 120.0, 250, 251)
    m3, _, fell3 = dual.select_output(False, 140.0, None, 248)
    assert m1 == "AI_NPU" and not fell1
    assert m2 == "AI_NPU_TEMP_HSV" and not fell2
    assert m3 == "HSV_FALLBACK" and fell3
    print("  [6/6 PASS] 6 TOPS NPU 连续 2 帧超耗时/异常自动切 HSV 双保险校验通过")

    print("=" * 78)
    print("ALL 6/6 CHECKS PASSED! 阶段 1 工程骨架全部达标！")
    print("=" * 78)


if __name__ == "__main__":
    main()
