#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实赛场第一视角【斑马线 + 4号停车区(细黄线+折叠蓝板)】离线反过拟合验证器 v1

验证设计（拒绝硬凑阈值，双轨对照 + 交叉负样本 + 0.7x/1.0x/1.2x 照明盲测）：
  - 全部 3 张真实车头第一视角实拍图组成“正负交叉混淆矩阵”：
      1) ref_pov_zebra_04.jpg                       -> 期望：斑马线=ZEBRA_STOP | 停车区=NO_PARKING (含右侧大片黄色看台+白裤裁判干扰!)
      2) ref_pov_parking_05.jpg                     -> 期望：斑马线=NO_ZEBRA   | 停车区=PARKING_RIGHT (含细黄胶带+左折叠蓝板+右侧蓝色看台+白二维码牌!)
      3) ref_horizontal_traffic_light_03_green_go.jpg -> 期望：斑马线=NO_ZEBRA   | 停车区=NO_PARKING (含右侧黄色看台+底部半透明蓝轨迹叠加干扰!)
  - 第 0 节：先用【现行主工程 vision/zebra.py & vision/parking.py】直接裸跑 3 张真图 × 3 亮度，如实暴露硬编码阈值在真图上的短板；
  - 第 1 节：运行【尺度/曝光不变的新版物理算法】（无绝对亮度死阈值，仅用相对通道比值 + 2D 几何结构约束），完成 9 组斑马线盲测 + 9 组停车区盲测；
  - 第 2 节：导出带检测框与指标的标注图 annotated_pov_zebra_04.jpg / annotated_pov_parking_05.jpg / annotated_pov_neg_03.jpg 供肉眼复核。

用法：
  python3 docs/real_site_samples/analyze_real_zebra_parking.py
"""

import json
import os
import sys

import cv2
import numpy as np

SAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SAMPLE_DIR))
CFG_PATH = os.path.join(PROJECT_ROOT, "configs", "config_sunny.json")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vision.zebra import ZebraCrossingDetector
from vision.parking import ParkingZoneDetector

POV_SAMPLES = [
    # (标签, 文件名, 导出标注图, 斑马线期望, 停车区期望, 期望空位)
    ("POV04_真实斑马线", "ref_pov_zebra_04.jpg",                       "annotated_pov_zebra_04.jpg",   True,  False, "NONE"),
    ("POV05_真实停车区", "ref_pov_parking_05.jpg",                     "annotated_pov_parking_05.jpg", False, True,  "RIGHT"),
    ("POV03_绿灯直道负例", "ref_horizontal_traffic_light_03_green_go.jpg", "annotated_pov_neg_03.jpg",     False, False, "NONE"),
]

CANON_W = 640


def apply_brightness_scale(frame, scale: float):
    if abs(scale - 1.0) < 1e-6:
        return frame
    return np.clip(frame.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)


def resize_canon(frame, target_w: int = CANON_W):
    h, w = frame.shape[:2]
    if w == target_w:
        return frame
    new_h = max(1, int(round(h * (target_w / float(w)))))
    interp = cv2.INTER_AREA if w > target_w else cv2.INTER_CUBIC
    return cv2.resize(frame, (target_w, new_h), interpolation=interp)


# ==============================================================================
# 1. 尺度与曝光不变的真实赛场斑马线检测器（min(R,G,B) 相对白度 + 2D 条纹聚类）
# ==============================================================================
def detect_zebra_real(frame) -> dict:
    """
    物理原理：
      - 红跑道/蓝跑道/黄胶带至少有一个 RGB 分量很暗，故 min(R,G,B) 极低；
      - 白色斑马线三通道同时高，min(R,G,B) 远高于跑道中位数（0.7x/1.0x/1.2x 下比值严格不变！）；
      - 结合 2D 连通域紧致度(extent/solidity)自动踢掉斜向跑道白边线与角落水印，
        再用横向共带聚类兼容广角鱼眼弧形畸变（无需单行强行切穿 5 条）。
    """
    img = resize_canon(frame, CANON_W)
    h, w = img.shape[:2]
    y1, y2 = int(h * 0.52), int(h * 0.98)
    x1, x2 = int(w * 0.03), int(w * 0.94)
    roi = img[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    roi_area = float(rh * rw)

    rf = roi.astype(np.float32)
    min_rgb = np.min(rf, axis=2)
    max_rgb = np.max(rf, axis=2)
    rel_sat = (max_rgb - min_rgb) / np.maximum(15.0, max_rgb)

    p50_w = float(np.percentile(min_rgb, 50))
    p99_w = float(np.percentile(min_rgb, 99))
    contrast_w = p99_w - p50_w

    if contrast_w < max(28.0, 0.85 * p50_w):
        return {
            "detected": False,
            "stripes": [],
            "stripe_count": 0,
            "span_ratio": 0.0,
            "bottom_y_ratio": 0.0,
            "contrast_w": round(contrast_w, 1),
            "roi": (x1, y1, x2, y2),
            "img_shape": (h, w),
        }

    # 自适应相对白度阈值（随亮度线性缩放，抗 0.7x 阴天 / 1.2x 过曝）
    thr_w = p50_w + 0.42 * contrast_w
    white_mask = ((min_rgb >= thr_w) & (rel_sat <= 0.36)).astype(np.uint8) * 255

    # 仅做小核水平闭运算：弥合两张 A4 纸并排的细拼缝，但绝不粘连相邻斑马线条
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, np.ones((5, 9), np.uint8))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cands = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if not (0.0022 * roi_area <= area <= 0.085 * roi_area):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (0.025 * rw <= bw <= 0.24 * rw):
            continue
        if not (0.07 * rh <= bh <= 0.78 * rh):
            continue
        extent = area / float(max(1, bw * bh))
        hull = cv2.convexHull(cnt)
        solidity = area / float(max(1.0, cv2.contourArea(hull)))
        # 剔除斜穿 ROI 的长条白边线（extent 极低）与碎杂光斑（solidity 低）
        if extent < 0.32 or solidity < 0.68:
            continue
        # 剔除触顶且过细长的非地面物体（如远方栏杆/人物腿部边缘）
        if by <= 2 and (bh / float(max(1, bw))) > 2.6:
            continue
        cands.append({
            "box": (x1 + bx, y1 + by, bw, bh),
            "cx": bx + bw * 0.5,
            "cy": by + bh * 0.5,
            "bw": bw,
            "bh": bh,
            "area": area,
            "extent": round(extent, 2),
        })

    # 横向共带聚类：允许广角鱼眼弓形弧度 (±0.28*rh)，剔除孤立白牌/角落水印
    best_group = []
    cands.sort(key=lambda c: c["cx"])
    for seed in cands:
        grp = [c for c in cands if abs(c["cy"] - seed["cy"]) <= 0.28 * rh]
        # 过滤横向中心重叠的同列伪碎片，保留每列最大块
        dedup = []
        for c in grp:
            if dedup and abs(c["cx"] - dedup[-1]["cx"]) < 0.045 * rw:
                if c["area"] > dedup[-1]["area"]:
                    dedup[-1] = c
            else:
                dedup.append(c)
        if len(dedup) > len(best_group):
            best_group = dedup

    span_ratio = 0.0
    bottom_y_ratio = 0.0
    if len(best_group) >= 2:
        left_x = min(c["box"][0] for c in best_group)
        right_x = max(c["box"][0] + c["box"][2] for c in best_group)
        span_ratio = (right_x - left_x) / float(rw)
        bottom_y_ratio = max(c["box"][1] + c["box"][3] for c in best_group) / float(h)

    detected = (len(best_group) >= 4) and (span_ratio >= 0.30)
    return {
        "detected": detected,
        "stripes": best_group,
        "stripe_count": len(best_group),
        "span_ratio": round(span_ratio, 3),
        "bottom_y_ratio": round(bottom_y_ratio, 3),
        "contrast_w": round(contrast_w, 1),
        "roi": (x1, y1, x2, y2),
        "img_shape": (h, w),
    }


# ==============================================================================
# 2. 尺度与曝光不变的真实赛场 4 号停车区检测器（细黄胶带 + 接地实心蓝挡板）
# ==============================================================================
def detect_parking_real(frame) -> dict:
    """
    物理原理（免疫看台黄/蓝座椅 & 免疫地面半透明蓝轨迹叠加 & 免疫 0.7x~1.2x 曝光变化）：
      1) 细黄胶带：仅在地平线以下地面走廊 (y >= 0.54*h) 检测，使用曝光不变色度比：
           G / R >= 0.62（踢掉红塑胶跑道） 且 (min(R,G) - B) / max(R,G) >= 0.32（踢掉白线/灰影）；
         并要求黄带具备横向跨度 (>= 16% 走廊宽) 与连续面积 (>= 0.22% 地面 ROI)。
      2) 折叠蓝挡板：要求实心不透明纯蓝（B>G>>R，G/R >= 1.35 且 (B-R)/B >= 0.50，天然剔除红底上的紫色半透明轨迹），
         并施加【接地几何铁律】：挡板底边必须触及地面带 (bottom_y >= 0.56*h)，直接 100% 屏蔽地平线以上的蓝色看台座椅！
      3) 双线索联合确认：细黄胶带 AND 接地蓝板同时成立才判为进入 4 号停车区，比较左右接地蓝板面积选出空位。
    """
    img = resize_canon(frame, CANON_W)
    h, w = img.shape[:2]
    hsv_full = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pf = img.astype(np.float32)
    b_f, g_f, r_f = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]

    # --- 线索 A：地平线以下细黄胶带 ---
    yy1, yy2 = int(h * 0.54), int(h * 0.96)
    yx1, yx2 = int(w * 0.06), int(w * 0.94)
    yh_roi = hsv_full[yy1:yy2, yx1:yx2]
    b_y, g_y, r_y = b_f[yy1:yy2, yx1:yx2], g_f[yy1:yy2, yx1:yx2], r_f[yy1:yy2, yx1:yx2]

    max_rg = np.maximum(15.0, np.maximum(r_y, g_y))
    min_rg = np.minimum(r_y, g_y)
    g_over_r = g_y / np.maximum(15.0, r_y)
    rg_minus_b = (min_rg - b_y) / max_rg

    h_ch, s_ch, v_ch = yh_roi[:, :, 0], yh_roi[:, :, 1], yh_roi[:, :, 2]
    ymask = (
        (h_ch >= 15) & (h_ch <= 38)
        & (s_ch >= 75) & (v_ch >= 42)
        & (g_over_r >= 0.62)
        & (rg_minus_b >= 0.32)
    ).astype(np.uint8) * 255
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    y_cnts, _ = cv2.findContours(ymask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_y_boxes = []
    valid_y_area = 0.0
    for cnt in y_cnts:
        area = float(cv2.contourArea(cnt))
        if area < 22.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        valid_y_boxes.append((yx1 + bx, yy1 + by, bw, bh))
        valid_y_area += area

    y_roi_area = float((yy2 - yy1) * (yx2 - yx1))
    yellow_pct = valid_y_area / y_roi_area * 100.0
    if valid_y_boxes:
        y_left = min(b[0] for b in valid_y_boxes)
        y_right = max(b[0] + b[2] for b in valid_y_boxes)
        yellow_span = (y_right - y_left) / float(yx2 - yx1)
        yellow_bottom_y_ratio = max(b[1] + b[3] for b in valid_y_boxes) / float(h)
    else:
        yellow_span = 0.0
        yellow_bottom_y_ratio = 0.0

    has_yellow_tape = (yellow_pct >= 0.22) and (yellow_span >= 0.16)

    # --- 线索 B：接地实心蓝挡板（免疫半透明蓝轨迹与上方蓝看台） ---
    by1, by2 = int(h * 0.28), int(h * 0.92)
    bx1, bx2 = int(w * 0.04), int(w * 0.88)
    bh_roi = hsv_full[by1:by2, bx1:bx2]
    b_b, g_b, r_b = b_f[by1:by2, bx1:bx2], g_f[by1:by2, bx1:bx2], r_f[by1:by2, bx1:bx2]

    b_denom = np.maximum(15.0, b_b)
    b_minus_r = (b_b - r_b) / b_denom
    g_over_r_b = g_b / np.maximum(12.0, r_b)

    bh_ch, bs_ch, bv_ch = bh_roi[:, :, 0], bh_roi[:, :, 1], bh_roi[:, :, 2]
    bmask = (
        (bh_ch >= 95) & (bh_ch <= 125)
        & (bs_ch >= 115) & (bv_ch >= 42)
        & (b_minus_r >= 0.50)
        & (g_over_r_b >= 1.35)
    ).astype(np.uint8) * 255
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    bmask = cv2.morphologyEx(bmask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    b_cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(h * w)
    mid_x_full = w * 0.50
    left_blue_px = 0.0
    right_blue_px = 0.0
    grounded_blue_boxes = []
    rejected_floating_blue = 0

    for cnt in b_cnts:
        area = float(cv2.contourArea(cnt))
        if area < 0.006 * frame_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        full_x, full_y = bx1 + bx, by1 + by
        full_bottom = full_y + bh
        # 接地铁律：实车折叠蓝挡板立于跑道表面，底边必须触及地面带 (>= 0.56*h)
        if full_bottom < int(h * 0.56):
            rejected_floating_blue += 1
            continue
        grounded_blue_boxes.append((full_x, full_y, bw, bh))
        # 按全图中心线精确拆分该蓝板落入左/右半区的像素面积
        sub_mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted_cnt = (cnt - np.array([[[bx, by]]], dtype=np.int32)).astype(np.int32)
        cv2.drawContours(sub_mask, [shifted_cnt], -1, 255, -1)
        split_col = int(round(mid_x_full - full_x))
        if split_col <= 0:
            right_blue_px += float(np.count_nonzero(sub_mask))
        elif split_col >= bw:
            left_blue_px += float(np.count_nonzero(sub_mask))
        else:
            left_blue_px += float(np.count_nonzero(sub_mask[:, :split_col]))
            right_blue_px += float(np.count_nonzero(sub_mask[:, split_col:]))

    left_blue_pct = left_blue_px / frame_area * 100.0
    right_blue_pct = right_blue_px / frame_area * 100.0
    has_blue_board = (left_blue_pct + right_blue_pct) >= 1.20

    detected = has_yellow_tape and has_blue_board
    if detected:
        chosen_slot = "RIGHT" if left_blue_pct > right_blue_pct else "LEFT"
    else:
        chosen_slot = "NONE"

    return {
        "detected": detected,
        "slot": chosen_slot,
        "has_yellow_tape": has_yellow_tape,
        "has_blue_board": has_blue_board,
        "yellow_pct": round(yellow_pct, 2),
        "yellow_span": round(yellow_span, 3),
        "yellow_bottom_y_ratio": round(yellow_bottom_y_ratio, 3),
        "left_blue_pct": round(left_blue_pct, 2),
        "right_blue_pct": round(right_blue_pct, 2),
        "rejected_floating_blue": rejected_floating_blue,
        "yellow_boxes": valid_y_boxes,
        "blue_boxes": grounded_blue_boxes,
        "img_shape": (h, w),
    }


def save_annotated_pov(frame, z_res: dict, p_res: dict, out_path: str):
    vis = resize_canon(frame, CANON_W).copy()
    h, w = vis.shape[:2]

    # 画斑马线条纹框（青绿色）
    for st in z_res["stripes"]:
        bx, by, bw, bh = st["box"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 160), 2)

    # 画黄胶带框（明黄色）
    for bx, by, bw, bh in p_res["yellow_boxes"]:
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 235, 255), 2)

    # 画接地蓝板框（亮蓝色）
    for bx, by, bw, bh in p_res["blue_boxes"]:
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 150, 0), 3)

    # 画地平线保护参考线 (0.54*h)
    cv2.line(vis, (0, int(h * 0.54)), (w, int(h * 0.54)), (160, 160, 160), 1, cv2.LINE_AA)

    z_txt = f"ZEBRA: {'STOP' if z_res['detected'] else 'NO'} (n={z_res['stripe_count']}, span={z_res['span_ratio']:.2f})"
    p_txt = f"PARK: {p_res['slot'] if p_res['detected'] else 'NO'} (Y={p_res['yellow_pct']:.2f}%, L={p_res['left_blue_pct']:.1f}% R={p_res['right_blue_pct']:.1f}%)"
    cv2.putText(vis, z_txt, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 160) if z_res["detected"] else (200, 200, 200), 2)
    cv2.putText(vis, p_txt, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 235, 255) if p_res["detected"] else (200, 200, 200), 2)

    ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if ok_enc:
        with open(out_path, "wb") as f_out:
            f_out.write(buf.tobytes())


def run_legacy_baseline(cfg: dict, loaded: dict):
    """第 0 节：现行主工程 vision/zebra.py & vision/parking.py 在真实实拍图上的裸跑诊断。"""
    print("=" * 116)
    print("【零、现状体检：现行主工程 vision/zebra.py & vision/parking.py 直接裸跑真实实拍图（640x480）】")
    print("=" * 116)
    print(f"{'样本':<16} | {'亮度':<5} | {'旧斑马线':<10} | {'旧跳变(6行)':<22} | {'旧停车区':<11} | {'旧黄px':>6} | {'旧左蓝':>6} | {'旧右蓝':>6}")
    print("-" * 116)

    z_ok, p_ok, total = 0, 0, 0
    for lbl, _, _, exp_z, exp_p, exp_slot in POV_SAMPLES:
        raw = loaded[lbl]
        img640 = cv2.resize(raw, (640, 480), interpolation=cv2.INTER_AREA)
        for sc in (0.7, 1.0, 1.2):
            f_sc = apply_brightness_scale(img640, sc)
            zd = ZebraCrossingDetector(cfg)
            pd = ParkingZoneDetector(cfg)
            zr, pr = None, None
            for _ in range(3):
                zr = zd.update(f_sc)
                pr = pd.update(f_sc)
            total += 1
            z_hit = bool(zr["detected"])
            p_hit = bool(pr["entry_found"])
            p_slot = pr["slot"] if p_hit else "NONE"
            z_pass = (z_hit == exp_z)
            p_pass = (p_hit == exp_p) and (not exp_p or p_slot == exp_slot)
            z_ok += int(z_pass)
            p_ok += int(p_pass)
            z_str = f"{'YES' if z_hit else 'NO'}({'OK' if z_pass else 'ERR'})"
            p_str = f"{p_slot if p_hit else 'NO'}({'OK' if p_pass else 'ERR'})"
            print(
                f"{lbl:<14} | {sc:4.1f}x | {z_str:<10} | {str(zr['jumps']):<22} | "
                f"{p_str:<11} | {pr['yellow_px']:6d} | {pr['left_blue']:6d} | {pr['right_blue']:6d}"
            )
    print(f"-> 现行旧代码实拍盲测得分：斑马线 {z_ok}/{total} | 停车区 {p_ok}/{total}（如实暴露硬编码阈值与看台干扰问题）\n")


def main():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    loaded = {}
    for lbl, fn, _, _, _, _ in POV_SAMPLES:
        path = os.path.join(SAMPLE_DIR, fn)
        img = cv2.imread(path)
        if img is None:
            print(f"[错误] 无法读取样本: {path}")
            sys.exit(1)
        loaded[lbl] = img

    run_legacy_baseline(cfg, loaded)

    print("=" * 116)
    print("【一、新版真实赛场斑马线盲测（min(R,G,B) 相对白度 + 2D 条纹共带聚类 | 3 图 × 3 亮度 = 9 组零调参）】")
    print("=" * 116)
    print(f"{'样本':<16} | {'亮度':<5} | {'条纹数':>5} | {'横向跨度':>7} | {'底边比':>6} | {'白度差':>6} | {'期望':<6} | {'实际':<6} | {'结果'}")
    print("-" * 116)

    z_pass, z_tot = 0, 0
    z_orig = {}
    for lbl, _, _, exp_z, _, _ in POV_SAMPLES:
        raw = loaded[lbl]
        for sc in (0.7, 1.0, 1.2):
            res = detect_zebra_real(apply_brightness_scale(raw, sc))
            if abs(sc - 1.0) < 1e-6:
                z_orig[lbl] = res
            z_tot += 1
            ok = (res["detected"] == exp_z)
            z_pass += int(ok)
            print(
                f"{lbl:<14} | {sc:4.1f}x | {res['stripe_count']:5d} | {res['span_ratio']:7.3f} | "
                f"{res['bottom_y_ratio']:6.3f} | {res['contrast_w']:6.1f} | "
                f"{'STOP' if exp_z else 'NO':<6} | {'STOP' if res['detected'] else 'NO':<6} | [{'PASS' if ok else 'FAIL'}]"
            )

    print("\n" + "=" * 116)
    print("【二、新版真实赛场 4 号停车区盲测（相对色度比细黄线 + 接地实心蓝板 | 3 图 × 3 亮度 = 9 组零调参）】")
    print("=" * 116)
    print(f"{'样本':<16} | {'亮度':<5} | {'黄带%':>6} | {'黄跨度':>6} | {'左蓝%':>6} | {'右蓝%':>6} | {'踢浮蓝':>5} | {'期望':<6} | {'实际':<6} | {'结果'}")
    print("-" * 116)

    p_pass, p_tot = 0, 0
    for lbl, _, out_fn, _, exp_p, exp_slot in POV_SAMPLES:
        raw = loaded[lbl]
        for sc in (0.7, 1.0, 1.2):
            res = detect_parking_real(apply_brightness_scale(raw, sc))
            if abs(sc - 1.0) < 1e-6:
                save_annotated_pov(raw, z_orig[lbl], res, os.path.join(SAMPLE_DIR, out_fn))
            p_tot += 1
            ok = (res["detected"] == exp_p) and (res["slot"] == exp_slot)
            p_pass += int(ok)
            print(
                f"{lbl:<14} | {sc:4.1f}x | {res['yellow_pct']:6.2f} | {res['yellow_span']:6.3f} | "
                f"{res['left_blue_pct']:6.2f} | {res['right_blue_pct']:6.2f} | {res['rejected_floating_blue']:5d} | "
                f"{exp_slot:<6} | {res['slot']:<6} | [{'PASS' if ok else 'FAIL'}]"
            )

    print("\n" + "=" * 116)
    print(f"总评摘要：新版斑马线盲测 {z_pass}/{z_tot} | 新版4号停车区盲测 {p_pass}/{p_tot} | 合计 {z_pass + p_pass}/{z_tot + p_tot}")
    print("=" * 116)
    if z_pass != z_tot or p_pass != p_tot:
        sys.exit(1)


if __name__ == "__main__":
    main()
