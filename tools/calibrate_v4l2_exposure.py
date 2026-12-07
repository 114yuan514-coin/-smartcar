#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ubuntu 实车双摄 V4L2 手动曝光一键现场标定工具（独立标定脚本，严禁在比赛主循环调用）

用法（小豚 XT-NetRC 实车到货后在车端 Ubuntu 执行）：
  python3 tools/calibrate_v4l2_exposure.py --dev /dev/cam_front
  python3 tools/calibrate_v4l2_exposure.py --dev /dev/cam_gimbal --sweep

功能：
  1. 自动运行 v4l2-ctl --list-ctrls，识别当前 UVC 摄像头真实的手动曝光控制项名与 min..max 范围；
  2. 可选对一组正整数绝对曝光值自动扫频抓帧，统计每档画面的亮度分布 (P50 / P95 / 过曝占比)；
  3. 直接输出推荐的 JSON 配置片段，5 分钟完成晴天 / 阴天 / 强反光 / 扫码 4 档实车曝光标定！
"""

import argparse
import re
import subprocess
import sys

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


def probe_v4l2_controls(dev_path: str) -> dict:
    ctrls = {}
    res = subprocess.run(
        ["v4l2-ctl", "-d", dev_path, "--list-ctrls"],
        capture_output=True,
        text=True,
        timeout=2.0,
    )
    if res.returncode != 0:
        raise RuntimeError(f"v4l2-ctl 执行失败 (code={res.returncode}): {res.stderr.strip()}")
    pat = re.compile(r"^\s*([a-zA-Z0-9_]+)\s+0x[0-9a-fA-F]+\s+\([^)]+\)\s*:(.*)$")
    for line in res.stdout.splitlines():
        m = pat.match(line)
        if not m:
            continue
        name, rest = m.group(1), m.group(2)
        info = {}
        for k in ("min", "max", "step", "default", "value"):
            km = re.search(rf"\b{k}=(-?\d+)", rest)
            if km:
                info[k] = int(km.group(1))
        ctrls[name] = info
    return ctrls


def read_v4l2_ctrl(dev_path: str, keys: list) -> dict:
    res = subprocess.run(
        ["v4l2-ctl", "-d", dev_path, f"--get-ctrl={','.join(keys)}"],
        capture_output=True,
        text=True,
        timeout=1.0,
    )
    out = {}
    if res.returncode == 0:
        for line in res.stdout.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                try:
                    out[k.strip()] = int(v.strip())
                except ValueError:
                    pass
    return out


def main():
    parser = argparse.ArgumentParser(description="smartcar_2026 Ubuntu 实车 V4L2 手动曝光现场标定工具")
    parser.add_argument("--dev", default="/dev/cam_front", help="摄像头 udev 永久别名（默认 /dev/cam_front）")
    parser.add_argument("--sweep", action="store_true", help="是否自动扫频多个绝对曝光值并评估画面亮度直方图")
    parser.add_argument("--values", default="25,45,70,110,160,240,350", help="扫频候选正整数曝光值（逗号分隔）")
    args = parser.parse_args()

    print("=" * 78)
    print(f"[V4L2 实车曝光标定工具] 设备: {args.dev}")
    try:
        ctrls = probe_v4l2_controls(args.dev)
    except Exception as exc:
        print(f"  [错误] 无法探测 V4L2 控制项: {exc}")
        print("  请确认在实车 Ubuntu 端已安装 v4l-utils (sudo apt install v4l-utils) 且 udev 别名存在。")
        sys.exit(1)

    ae_key = "auto_exposure" if "auto_exposure" in ctrls else (
        "exposure_auto" if "exposure_auto" in ctrls else None
    )
    exp_key = "exposure_time_absolute" if "exposure_time_absolute" in ctrls else (
        "exposure_absolute" if "exposure_absolute" in ctrls else None
    )
    print(f"  探测到自动曝光控制项: {ae_key} -> {ctrls.get(ae_key)}")
    print(f"  探测到绝对曝光控制项: {exp_key} -> {ctrls.get(exp_key)}")

    if not args.sweep:
        print("\n提示：加上 --sweep 可对候选绝对曝光值自动抓帧并推荐晴天/阴天/强反光/扫码最佳值。")
        return

    if cv2 is None or np is None:
        print("  [错误] 当前环境缺少 opencv-python / numpy，无法抓帧分析亮度。")
        sys.exit(1)
    if ae_key is None or exp_key is None:
        print("  [错误] 该摄像头未暴露标准 V4L2 曝光控制项。")
        sys.exit(1)

    cmin = ctrls[exp_key].get("min", 1)
    cmax = ctrls[exp_key].get("max", 10000)
    candidates = []
    for tok in args.values.split(","):
        tok = tok.strip()
        if tok:
            v = max(cmin, min(cmax, int(tok)))
            if v not in candidates:
                candidates.append(v)

    cap = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"  [错误] 无法打开摄像头: {args.dev}")
        sys.exit(1)

    print(f"\n{'目标曝光':>8} | {'回读曝光':>8} | {'P50亮度':>8} | {'P95亮度':>8} | {'过曝(>245)%':>11} | 推荐场景")
    print("-" * 78)
    best_drive = None
    best_qr = None
    try:
        for val in candidates:
            subprocess.run(
                ["v4l2-ctl", "-d", args.dev, "-c", f"{ae_key}=1", "-c", f"{exp_key}={val}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
            )
            rb = read_v4l2_ctrl(args.dev, [ae_key, exp_key])
            # 丢弃前 6 帧等待 CMOS 曝光生效
            frame = None
            for _ in range(8):
                ok, f = cap.read()
                if ok:
                    frame = f
            if frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            p50 = float(np.percentile(gray, 50))
            p95 = float(np.percentile(gray, 95))
            over_pct = float(np.mean(gray >= 245)) * 100.0
            tag = ""
            if 95.0 <= p50 <= 145.0 and over_pct < 3.0:
                tag = "★ 适合常规循迹/锥桶"
                if best_drive is None:
                    best_drive = val
            elif 65.0 <= p50 <= 115.0 and over_pct < 0.8:
                tag = "★ 适合强光扫码(防反光)"
                if best_qr is None:
                    best_qr = val
            print(f"{val:8d} | {rb.get(exp_key, -1):8d} | {p50:8.1f} | {p95:8.1f} | {over_pct:10.2f}% | {tag}")
    finally:
        cap.release()

    print("-" * 78)
    print("建议写入 configs/config_*.json 的 camera 字段（保持 exposure_unit='v4l2_abs'）：")
    print(f'  "exposure_unit": "v4l2_abs",')
    print(f'  "manual_exposure": {best_drive if best_drive is not None else candidates[len(candidates)//2]},')
    print(f'  "qr_manual_exposure": {best_qr if best_qr is not None else candidates[0]}')
    print("=" * 78)


if __name__ == "__main__":
    main()
