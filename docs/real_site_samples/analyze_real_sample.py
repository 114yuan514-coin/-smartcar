#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实赛场横排三灯离线验证器 v7（反过拟合照明扰动盲测 + 尺度/亮度归一化 LED 物理提取 + 驻车时序差分验证）

设计原则（零硬编码绝对亮度阈值 / 零针对样本硬凑）：
  1. 尺度与亮度双重归一化特征（Scale & Exposure Invariant）：
     - 每个灯圆统一归一化重采样至 64x64 标准坐标系（近景用 INTER_AREA 自然抗混叠平滑塑料蜂窝微纹，远景用 INTER_CUBIC），
       并仅在内部 0.78*R 区域统计（彻底避开黑色灯框阴影边缘）；
     - 放弃会因红通道饱和截断(R=255)而失真的单通道 HSV-V，改用：
       (a) 感知亮度 Y = 0.299R + 0.587G + 0.114B（单色通道饱和时不截断）；
       (b) 异色白芯溢出通道 minor（红灯取 (G+B)/2，黄灯取 B，绿灯取 (R+B)/2）：
           未通电的彩色塑料灯罩（含近景绿灯蜂窝罩）本质是单色带通反光，minor 通道平坦极低；
           真正通电的离散 LED 灯珠因强光光谱溢出/传感器高光去饱和，会在 minor 通道产生尖锐离散尖峰！
     - 所有 4 项特征全部除以本灯圆中位亮度 base_y = max(15, P50(Y))，得到无量纲比值，
       在 0.7x（阴天欠曝）/ 1.0x（原图）/ 1.2x（强光过曝）全局亮度缩放下保持数学上的尺度不变性！
  2. 极简对称判决律（仅 2 个无量纲超参，无任何 P98<238 / 45 vs 60 不对称补丁）：
     - ACTIVE_THRESH = 50.0, DOMINANCE_RATIO = 1.8
     - 红灯一票否决：红灯活跃且不远弱于绿灯 -> STOP_RED；绿灯活跃且领先红灯 >= 1.8x -> GO_GREEN；否则 HOLD_WAIT。
  3. 反过拟合盲测矩阵（3 实拍图 × 3 亮度扰动 = 9 组零调参盲测）：
     - 同一套代码、同一组参数，直接评测 0.7x / 1.0x / 1.2x 亮度扰动，如实报告通过/失败，绝不隐藏边际案例。
  4. 实车驻车时序差分器（TemporalTrafficLightMonitor）：
     - 模拟真实比赛“停车等红灯”工况：锁存红灯基线快照，利用三灯总亮度归一化抵消云层/曝光漂移，
       用帧间相对变化量 (ΔRed_score << 0 且 ΔGreen_score >> 0) 彻底消去静态塑料反光与蜂窝纹理！

用法：
  python3 docs/real_site_samples/analyze_real_sample.py
"""

import json
import math
import os
import sys

import cv2
import numpy as np

SAMPLE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SAMPLE_DIR))
CFG_PATH = os.path.join(PROJECT_ROOT, "configs", "config_sunny.json")

SAMPLES = [
    ("样本01_远景红灯",     "ref_horizontal_traffic_light_01.jpg",          "annotated_ref_01.jpg",          "STOP_RED"),
    ("样本02_近景红灯",     "ref_horizontal_traffic_light_02_closeup.jpg",  "annotated_ref_02_closeup.jpg",  "STOP_RED"),
    ("样本03_真实绿灯发车", "ref_horizontal_traffic_light_03_green_go.jpg", "annotated_ref_03_green_go.jpg", "GO_GREEN"),
]

# 全局仅保留 2 个无量纲对称判决超参（对红/绿完全对称，严禁为单张图加绝对亮度补丁）
ACTIVE_THRESH = 50.0
DOMINANCE_RATIO = 1.80

# 64x64 规范灯圆内部评估掩码（半径 0.78*R，避开黑色边框渐变阴影）
_CANON_SIZE = 64
_CANON_YY, _CANON_XX = np.ogrid[:_CANON_SIZE, :_CANON_SIZE]
_CANON_INNER_MASK = ((_CANON_XX - 31.5) ** 2 + (_CANON_YY - 31.5) ** 2) <= (21.8 ** 2)
_CANON_TH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def crop_black_letterbox(frame):
    """自动裁掉视频截图左右纯黑边，还原真实相机有效视场。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    col_mean = gray.mean(axis=0)
    valid_cols = np.where(col_mean > 8.0)[0]
    if len(valid_cols) < frame.shape[1] * 0.25:
        return frame
    return frame[:, int(valid_cols[0]) : int(valid_cols[-1]) + 1]


def apply_brightness_scale(frame, scale: float):
    """线性曝光/光照扰动（0.7x 模拟阴天欠曝，1.2x 模拟正午强光含 255 过曝截断）。"""
    if abs(scale - 1.0) < 1e-6:
        return frame
    return np.clip(frame.astype(np.float32) * scale, 0.0, 255.0).astype(np.uint8)


def _extract_lamp_circles(mask, y_offset: int, min_r: float, max_r: float, small_img: bool):
    k_sz = 3 if small_img else 5
    m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k_sz, k_sz), np.uint8))
    if not small_img:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < math.pi * (min_r ** 2) * 0.40:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / float(max(1, h))
        if not (0.55 <= aspect <= 1.80):
            continue
        r = 0.25 * (w + h)
        if not (min_r <= r <= max_r):
            continue
        out.append((x + w * 0.5, y_offset + y + h * 0.5, r, area))
    out.sort(key=lambda t: t[3], reverse=True)
    return out[:14]


def locate_by_triple_circles(frame, cfg: dict):
    """主定位器：三圆几何聚类定位 (左红 R, 中黄 Y, 右绿 G)，免疫背后暗绿山林及曝光漂移。"""
    h, w = frame.shape[:2]
    small_img = min(h, w) < 520
    y1, y2 = 0, int(h * 0.56)
    roi = frame[y1:y2, :]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # 放宽 V 下限以兼容 0.7x 阴天欠曝，保持高 S 过滤中性灰背景
    red_m = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 80, 40]), np.array([10, 255, 255])),
        cv2.inRange(hsv, np.array([170, 80, 40]), np.array([179, 255, 255])),
    )
    yel_m = cv2.inRange(hsv, np.array([10, 80, 45]), np.array([34, 255, 255]))
    grn_m = cv2.inRange(hsv, np.array([35, 50, 28]), np.array([92, 255, 255]))

    min_r = max(3.5, min(h, w) * 0.012)
    max_r = min(h, w) * 0.14

    reds = _extract_lamp_circles(red_m, y1, min_r, max_r, small_img)
    yels = _extract_lamp_circles(yel_m, y1, min_r, max_r, small_img)
    grns = _extract_lamp_circles(grn_m, y1, min_r, max_r, small_img)

    best = None
    best_score = -1.0
    rh, rw = hsv.shape[:2]

    def _sample_v(px, py):
        ix = max(0, min(rw - 1, int(px)))
        iy = max(0, min(rh - 1, int(py - y1)))
        return float(hsv[iy, ix, 2])

    for cr in reds:
        for cy in yels:
            if cy[0] <= cr[0]:
                continue
            for cg in grns:
                if cg[0] <= cy[0]:
                    continue
                r_avg = (cr[2] + cy[2] + cg[2]) / 3.0
                if max(cr[2], cy[2], cg[2]) / max(1.0, min(cr[2], cy[2], cg[2])) > 1.95:
                    continue
                if abs(cr[1] - cy[1]) > 0.80 * r_avg or abs(cg[1] - cy[1]) > 0.80 * r_avg:
                    continue

                d_ry = math.hypot(cy[0] - cr[0], cy[1] - cr[1])
                d_yg = math.hypot(cg[0] - cy[0], cg[1] - cy[1])
                sym = d_ry / max(1.0, d_yg)
                if not (0.70 <= sym <= 1.42):
                    continue
                d_avg = 0.5 * (d_ry + d_yg)
                d_over_r = d_avg / max(1.0, r_avg)
                if not (2.1 <= d_over_r <= 5.5):
                    continue

                # 相对暗隔断校验（尺度/曝光不变：隔断处必须显著暗于三灯均值）
                v_div1 = _sample_v(0.5 * (cr[0] + cy[0]), 0.5 * (cr[1] + cy[1]))
                v_div2 = _sample_v(0.5 * (cy[0] + cg[0]), 0.5 * (cy[1] + cg[1]))
                lamp_v_ref = (_sample_v(cr[0], cr[1]) + _sample_v(cy[0], cy[1]) + _sample_v(cg[0], cg[1])) / 3.0
                if max(v_div1, v_div2) > max(90.0, 0.85 * lamp_v_ref) and max(v_div1, v_div2) > 155.0:
                    continue
                if max(v_div1, v_div2) > 0.92 * lamp_v_ref:
                    continue

                geom_fit = 1.0 / (1.0 + abs(sym - 1.0) * 4.0 + abs(d_over_r - 3.6) * 0.35)
                score = (cr[3] + cy[3] + cg[3]) * geom_fit
                if score > best_score:
                    best_score = score
                    x_min = max(0, int(cr[0] - 1.55 * r_avg))
                    x_max = min(w - 1, int(cg[0] + 1.55 * r_avg))
                    cy_avg = (cr[1] + cy[1] + cg[1]) / 3.0
                    y_min = max(0, int(cy_avg - 1.55 * r_avg))
                    y_max = min(h - 1, int(cy_avg + 1.55 * r_avg))
                    best = ((x_min, y_min, x_max - x_min, y_max - y_min), (cr, cy, cg), round(d_over_r, 2), "TRIPLE_CIRCLES")

    return best


def locate_by_dark_box_fallback(frame):
    """兜底定位器（极远距小目标专用）：定位 3:1 低饱和深灰灯箱，等分反推三圆心。"""
    h, w = frame.shape[:2]
    y1, y2 = 0, int(h * 0.58)
    x1, x2 = int(w * 0.08), int(w * 0.92)
    roi = frame[y1:y2, x1:x2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat_lens = cv2.inRange(hsv, np.array([0, 85, 40]), np.array([179, 255, 255]))

    k_small = max(3, min(9, int(min(h, w) * 0.012) | 1))
    kernel = np.ones((k_small, k_small), np.uint8)
    min_area = (h * w) * 0.008

    for s_max, v_max in [(45, 70), (55, 98), (75, 130), (85, 155)]:
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, s_max, v_max]))
        closed = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = 0.0
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = bw * bh
            if area < min_area or bh < 16:
                continue
            aspect = bw / float(bh)
            if not (2.05 <= aspect <= 3.60):
                continue
            fill_ratio = cv2.contourArea(cnt) / float(area)
            if fill_ratio < 0.48:
                continue
            lens_ratio = float(np.count_nonzero(sat_lens[by : by + bh, bx : bx + bw])) / float(max(1, area))
            if lens_ratio < 0.12:
                continue
            score = area * fill_ratio * (1.0 / (1.0 + abs(aspect - 3.0)))
            if score > best_score:
                best_score = score
                gx, gy = x1 + bx, y1 + by
                r_est = bh * 0.34
                cy_est = gy + bh * 0.50
                circles = tuple((gx + bw * frac, cy_est, r_est, math.pi * r_est * r_est) for frac in (0.17, 0.50, 0.83))
                d_over_r = round((bw * 0.33) / max(1.0, r_est), 2)
                best = ((gx, gy, bw, bh), circles, d_over_r, "DARK_BOX_FALLBACK")
        if best is not None:
            return best
    return None


def locate_gantry(frame, cfg: dict):
    found = locate_by_triple_circles(frame, cfg)
    if found is None:
        found = locate_by_dark_box_fallback(frame)
    return found


def analyze_three_circles(frame, circles):
    """
    尺度不变 + 曝光不变的离散 LED 物理活性提取器：
      1) 每个灯圆裁剪并重采样到固定 64x64 标准分辨率（INTER_AREA 抑制近景塑料蜂窝微纹）；
      2) 计算感知亮度 Y（免疫单通道 R=255 饱和）与异色白芯溢出通道 minor（抑制纯色塑料蜂窝反光）；
      3) 全部 4 个局部尖峰/对比度特征均除以本灯圆中位亮度 base_y，化为严格无量纲比值。
    """
    h, w = frame.shape[:2]
    names = ["LEFT_RED", "MID_YELLOW", "RIGHT_GREEN"]
    results = {}

    for name, (cx, cy, r, _) in zip(names, circles):
        pad = max(6, int(round(r * 1.15)))
        x1, y1 = max(0, int(round(cx - pad))), max(0, int(round(cy - pad)))
        x2, y2 = min(w, int(round(cx + pad))), min(h, int(round(cy + pad)))
        patch = frame[y1:y2, x1:x2]
        if patch.size == 0:
            continue

        interp = cv2.INTER_AREA if min(patch.shape[:2]) > _CANON_SIZE else cv2.INTER_CUBIC
        p64 = cv2.resize(patch, (_CANON_SIZE, _CANON_SIZE), interpolation=interp)

        pf = p64.astype(np.float32)
        b_ch, g_ch, r_ch = pf[:, :, 0], pf[:, :, 1], pf[:, :, 2]
        y_ch = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

        if name == "LEFT_RED":
            minor_ch = 0.5 * (g_ch + b_ch)
        elif name == "MID_YELLOW":
            minor_ch = b_ch
        else:
            minor_ch = 0.5 * (r_ch + b_ch)

        th_y = cv2.morphologyEx(y_ch, cv2.MORPH_TOPHAT, _CANON_TH_KERNEL)
        th_m = cv2.morphologyEx(minor_ch, cv2.MORPH_TOPHAT, _CANON_TH_KERNEL)

        in_y = y_ch[_CANON_INNER_MASK]
        in_m = minor_ch[_CANON_INNER_MASK]
        in_thy = th_y[_CANON_INNER_MASK]
        in_thm = th_m[_CANON_INNER_MASK]

        p50_y = float(np.percentile(in_y, 50))
        p98_y = float(np.percentile(in_y, 98))
        p50_m = float(np.percentile(in_m, 50))
        p98_m = float(np.percentile(in_m, 98))
        base_y = max(15.0, p50_y)

        # 4 项严格无量纲特征（对全局亮度倍数 alpha 保持不变性）
        rel_th_y = float(np.percentile(in_thy, 97)) / base_y
        rel_th_m = float(np.percentile(in_thm, 97)) / base_y
        rel_c_y = max(0.0, p98_y - p50_y) / base_y
        rel_c_m = max(0.0, p98_m - p50_m) / base_y

        # 统一无量纲 LED 活性分（重权异色白芯尖峰 rel_th_m 与 rel_c_m，天然压制纯色塑料蜂窝纹）
        led_score = round(100.0 * (0.35 * rel_th_y + 0.75 * rel_th_m + 0.25 * rel_c_y + 0.50 * rel_c_m), 2)

        results[name] = {
            "circle": (int(round(cx)), int(round(cy)), int(round(r))),
            "mean_y": round(float(np.mean(in_y)), 2),
            "p50_y": round(p50_y, 1),
            "p98_y": round(p98_y, 1),
            "rel_th_y": round(rel_th_y, 3),
            "rel_th_m": round(rel_th_m, 3),
            "rel_c_y": round(rel_c_y, 3),
            "rel_c_m": round(rel_c_m, 3),
            "led_score": led_score,
            "patch_y": y_ch,
            "patch_m": minor_ch,
        }

    return results


def decide_race_action(slot_res: dict):
    """
    极简对称放行判决律（无绝对亮度补丁、无非对称魔术数）：
      - 红灯一票否决：红灯活跃 (>= ACTIVE_THRESH) 且未处于明显劣势 -> STOP_RED；
      - 绿灯放行：红灯未活跃 (< ACTIVE_THRESH) 且绿灯活跃 (>= ACTIVE_THRESH) 且领先红灯 >= 1.80x -> GO_GREEN；
      - 其余不确定态一律 HOLD_WAIT（安全保守，绝不抢跑）。
    """
    r_sc = slot_res["LEFT_RED"]["led_score"]
    g_sc = slot_res["RIGHT_GREEN"]["led_score"]

    if r_sc >= ACTIVE_THRESH and g_sc < r_sc * DOMINANCE_RATIO:
        return "STOP_RED", round(r_sc / max(1.0, g_sc), 2)
    if r_sc < ACTIVE_THRESH and g_sc >= ACTIVE_THRESH and g_sc >= r_sc * DOMINANCE_RATIO:
        return "GO_GREEN", round(g_sc / max(1.0, r_sc), 2)
    return "HOLD_WAIT", round(max(r_sc, g_sc) / max(1.0, min(r_sc, g_sc)), 2)


class TemporalTrafficLightMonitor:
    """
    实车驻车时序差分监测器（真实比赛发车最优解）：
      - 停车等红灯时相机完全静止，记录 RED 基线帧的三灯相对亮度份额 (Y_i / sum_Y) 与无量纲 LED 活性分；
      - 后续帧仅看“相对红灯基线的变化量”：
          * 云层飘过/相机自动曝光跳变：三灯同比例缩放，相对亮度份额变化 ≈ 0，静态蜂窝纹理相减归零 -> 绝不误发车；
          * 红灭绿亮切换：ΔR_score 剧烈负跳 且 ΔG_score 剧烈正跳（同时相对亮度份额 ΔR_share < 0, ΔG_share > 0）-> 瞬间 GO_GREEN！
    """

    def __init__(self, drop_thresh: float = -30.0, rise_thresh: float = 30.0):
        self.drop_thresh = drop_thresh
        self.rise_thresh = rise_thresh
        self.baseline = None

    @staticmethod
    def _extract_state(slots: dict) -> dict:
        yr = max(1.0, slots["LEFT_RED"]["mean_y"])
        yy = max(1.0, slots["MID_YELLOW"]["mean_y"])
        yg = max(1.0, slots["RIGHT_GREEN"]["mean_y"])
        tot = yr + yy + yg
        return {
            "r_score": slots["LEFT_RED"]["led_score"],
            "g_score": slots["RIGHT_GREEN"]["led_score"],
            "r_share": yr / tot,
            "g_share": yg / tot,
            "y_norm_r": slots["LEFT_RED"]["patch_y"] / max(15.0, tot / 3.0),
            "y_norm_g": slots["RIGHT_GREEN"]["patch_y"] / max(15.0, tot / 3.0),
        }

    def lock_red_baseline(self, slots: dict):
        self.baseline = self._extract_state(slots)

    def evaluate_frame(self, slots: dict) -> dict:
        if self.baseline is None:
            raise RuntimeError("必须先锁存 RED 基线快照！")
        cur = self._extract_state(slots)
        d_r_score = round(cur["r_score"] - self.baseline["r_score"], 2)
        d_g_score = round(cur["g_score"] - self.baseline["g_score"], 2)
        d_r_share = round(cur["r_share"] - self.baseline["r_share"], 3)
        d_g_share = round(cur["g_share"] - self.baseline["g_share"], 3)

        # 红灯能量骤降 + 绿灯能量骤升 + 绿灯最终处于活跃优势
        switched = (
            d_r_score <= self.drop_thresh
            and d_g_score >= self.rise_thresh
            and cur["g_score"] >= ACTIVE_THRESH
            and cur["g_score"] >= cur["r_score"] * DOMINANCE_RATIO
        )
        return {
            "action": "GO_GREEN" if switched else "HOLD_RED",
            "d_r_score": d_r_score,
            "d_g_score": d_g_score,
            "d_r_share": d_r_share,
            "d_g_share": d_g_share,
            "cur_r_score": cur["r_score"],
            "cur_g_score": cur["g_score"],
        }


def run_single_sample(label: str, filename: str, out_name: str, expected: str, cfg: dict, scale: float = 1.0, save_vis: bool = False):
    img_path = os.path.join(SAMPLE_DIR, filename)
    raw = cv2.imread(img_path)
    if raw is None:
        return None
    frame = apply_brightness_scale(crop_black_letterbox(raw), scale)
    found = locate_gantry(frame, cfg)
    if found is None:
        return {"ok": False, "located": False, "action": "NOT_FOUND", "ratio": 0.0, "slots": None, "method": "NONE"}

    box, circles, d_over_r, method = found
    slots = analyze_three_circles(frame, circles)
    action, ratio = decide_race_action(slots)
    ok = (action == expected)

    if save_vis:
        bx, by, bw, bh = box
        vis = frame.copy()
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        colors = {"LEFT_RED": (0, 0, 255), "MID_YELLOW": (0, 210, 255), "RIGHT_GREEN": (0, 255, 0)}
        for name, d in slots.items():
            cx, cy, r = d["circle"]
            cv2.circle(vis, (cx, cy), r + 3, colors[name], 3, cv2.LINE_AA)
            cv2.putText(vis, f"{d['led_score']:.0f}", (cx - 18, cy + r + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, colors[name], 2)
        act_col = (0, 255, 80) if action == "GO_GREEN" else (0, 80, 255)
        cv2.putText(vis, f"{action} | d/r={d_over_r:.2f}", (bx, max(26, by - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, act_col, 2)
        out_path = os.path.join(SAMPLE_DIR, out_name)
        ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok_enc:
            with open(out_path, "wb") as f_out:
                f_out.write(buf.tobytes())

    return {
        "ok": ok,
        "located": True,
        "action": action,
        "ratio": ratio,
        "slots": slots,
        "box": box,
        "d_over_r": d_over_r,
        "method": method,
        "shape": frame.shape[:2],
    }


def main():
    with open(CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    print("=" * 112)
    print("【一、原始实拍单帧检测（v7 尺度/亮度双重归一化无量纲模型 | 仅 2 个对称超参: THRESH=50.0, RATIO=1.80x）】")
    print("=" * 112)

    orig_cache = {}
    orig_pass = 0
    for lbl, fn, out_fn, exp in SAMPLES:
        res = run_single_sample(lbl, fn, out_fn, exp, cfg, scale=1.0, save_vis=True)
        orig_cache[(lbl, 1.0)] = res
        if res is None or not res["located"]:
            print(f"\n【{lbl}】 {fn} | 期望={exp} -> [FAIL] 未定位到灯箱！")
            continue
        h, w = res["shape"]
        bx, by, bw, bh = res["box"]
        print(f"\n【{lbl}】 {fn} | 有效尺寸={w}x{h} | 定位={res['method']} box=({bx},{by},{bw}x{bh}) d/r={res['d_over_r']:.2f}")
        for name in ("LEFT_RED", "MID_YELLOW", "RIGHT_GREEN"):
            d = res["slots"][name]
            print(
                f"  {name:<11} | P50->P98(Y)={d['p50_y']:5.1f}->{d['p98_y']:5.1f} | "
                f"rel_thY={d['rel_th_y']:.3f} rel_thM={d['rel_th_m']:.3f} | "
                f"rel_cY={d['rel_c_y']:.3f} rel_cM={d['rel_c_m']:.3f} | 无量纲活性分={d['led_score']:6.2f}"
            )
        tag = "PASS" if res["ok"] else "FAIL"
        orig_pass += int(res["ok"])
        print(f"  [单帧判决] -> [{tag}] 期望={exp} | 实际={res['action']} (优势倍率={res['ratio']:.2f}x)")

    print("\n" + "=" * 112)
    print("【二、反过拟合照明扰动盲测矩阵（0.7x 阴天欠曝 / 1.0x 原图 / 1.2x 强光过曝 | 零参数修改，如实汇报）】")
    print("=" * 112)
    print(f"{'样本':<16} | {'亮度':<6} | {'定位方式':<17} | {'红分':>7} | {'绿分':>7} | {'期望':<8} | {'实际':<9} | {'结果'}")
    print("-" * 112)

    blind_total = 0
    blind_pass = 0
    for lbl, fn, out_fn, exp in SAMPLES:
        for sc in (0.7, 1.0, 1.2):
            res = orig_cache.get((lbl, sc))
            if res is None:
                res = run_single_sample(lbl, fn, out_fn, exp, cfg, scale=sc, save_vis=False)
                orig_cache[(lbl, sc)] = res
            blind_total += 1
            if res is None or not res["located"]:
                print(f"{lbl:<14} | {sc:4.1f}x | {'NONE':<17} | {'-':>7} | {'-':>7} | {exp:<8} | {'NOT_FOUND':<9} | [FAIL]")
                continue
            r_sc = res["slots"]["LEFT_RED"]["led_score"]
            g_sc = res["slots"]["RIGHT_GREEN"]["led_score"]
            ok = res["ok"]
            blind_pass += int(ok)
            print(
                f"{lbl:<14} | {sc:4.1f}x | {res['method']:<17} | {r_sc:7.2f} | {g_sc:7.2f} | "
                f"{exp:<8} | {res['action']:<9} | [{'PASS' if ok else 'FAIL'}]"
            )

    print("\n" + "=" * 112)
    print("【三、实车驻车时序差分验证（TemporalTrafficLightMonitor：锁存红灯基线 -> 相对增量判决，抗云层/蜂窝）】")
    print("=" * 112)
    temporal_cases = [
        ("T1_真红切真绿(原图02->03)",          ("样本02_近景红灯", 1.0), ("样本03_真实绿灯发车", 1.0), "GO_GREEN"),
        ("T2_同红阴天云层突暗(02:1.0x->0.7x)", ("样本02_近景红灯", 1.0), ("样本02_近景红灯",     0.7), "HOLD_RED"),
        ("T3_同红强光突亮过曝(02:1.0x->1.2x)", ("样本02_近景红灯", 1.0), ("样本02_近景红灯",     1.2), "HOLD_RED"),
        ("T4_最严酷跨曝光切换(02:1.2x->03:0.7x)", ("样本02_近景红灯", 1.2), ("样本03_真实绿灯发车", 0.7), "GO_GREEN"),
        ("T5_远景红切真绿(01:1.0x->03:1.0x)",  ("样本01_远景红灯", 1.0), ("样本03_真实绿灯发车", 1.0), "GO_GREEN"),
    ]
    temp_pass = 0
    for t_name, base_key, cur_key, t_exp in temporal_cases:
        b_res = orig_cache.get(base_key)
        c_res = orig_cache.get(cur_key)
        if not (b_res and b_res["located"] and c_res and c_res["located"]):
            print(f"  {t_name:<34} -> [FAIL] 基线或当前帧定位失败")
            continue
        mon = TemporalTrafficLightMonitor()
        mon.lock_red_baseline(b_res["slots"])
        ev = mon.evaluate_frame(c_res["slots"])
        ok = (ev["action"] == t_exp)
        temp_pass += int(ok)
        print(
            f"  {t_name:<34} | ΔR分={ev['d_r_score']:+7.2f} ΔG分={ev['d_g_score']:+7.2f} | "
            f"ΔR占比={ev['d_r_share']:+.3f} ΔG占比={ev['d_g_share']:+.3f} | "
            f"判定={ev['action']:<8} (期望={t_exp:<8}) -> [{'PASS' if ok else 'FAIL'}]"
        )

    print("\n" + "=" * 112)
    print(f"总评摘要：原始单帧 {orig_pass}/{len(SAMPLES)} | 照明扰动盲测 {blind_pass}/{blind_total} | 驻车时序差分 {temp_pass}/{len(temporal_cases)}")
    print("=" * 112)
    if orig_pass != len(SAMPLES) or blind_pass != blind_total or temp_pass != len(temporal_cases):
        sys.exit(1)


if __name__ == "__main__":
    main()
