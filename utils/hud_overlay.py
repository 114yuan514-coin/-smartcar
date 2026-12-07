#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一视角 AR 牵引带、预瞄准星与目标测距 HUD 叠加模块（实车图传 & 仿真通用）
设计铁律：
  - 永远在 frame.copy() 上绘制，绝不污染送入 vision/ 的原始 BGR 帧（防止蓝色牵引带串色进蓝锥桶/蓝挡板检测器！）；
  - 纯 OpenCV 轻量矢量绘制（< 1.5ms/帧），完全满足 20~30FPS 5G 图传实时性；
  - 包含：半透明弯曲牵引走廊、白色预瞄准星圆环、锥桶单目测距框、红绿灯圆环锁定与间距/半径比标签、扫码瞄准框。
"""

import math

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


def _draw_label_box(img, text: str, x: int, y: int, text_color=(70, 225, 255),
                    bg_color=(18, 22, 28), scale: float = 0.55):
    """绘制高对比度黑底亮字标签（模拟实车 HUD 黑底金字效果）。"""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    h, w = img.shape[:2]
    x = max(4, min(w - tw - 12, int(x)))
    y = max(th + 8, min(h - 6, int(y)))
    overlay = img.copy()
    cv2.rectangle(overlay, (x - 4, y - th - 5), (x + tw + 6, y + baseline + 3), bg_color, -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, 1, cv2.LINE_AA)


def estimate_ground_dist_m(bottom_y: float, y_horizon: float = 215.0, k_y: float = 78.75) -> float:
    """单目固定视角接地目标测距：dist = K_y / (bottom_y - y_horizon)。"""
    dy = max(8.0, float(bottom_y) - float(y_horizon))
    return max(0.10, min(9.99, float(k_y) / dy))


def _draw_dashed_rect(img, pt1, pt2, color, thickness: int = 1, dash: int = 6):
    """绘制虚线矩形框（用于仅范围瞄准提示、不牵引控车的 SCAN / IGNORE 目标）。"""
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness, cv2.LINE_AA)


def draw_front_ar_hud(
    frame,
    steer_deg: float = 0.0,
    target_x: float = None,
    warn_edge: bool = False,
    cone: dict = None,
    zebra_bottom_y: int = 0,
    parking_slot: str = None,
    stage: str = "",
    range_targets: list = None,
    scan_range_m: tuple = (0.25, 4.50),
):
    """
    在前视摄像头画面副本上叠加 AR 牵引走廊 + 白色预瞄准星 + 测定范围内全物体瞄准提示。
    说明：
      - range_targets 中的物体按 role 分三级显示，绝不改变控车逻辑：
          * "ACTIVE" : 当前阶段真正控车目标（亮橙实框 + 黑底金字）
          * "SCAN"   : 测定范围内已感知、但当前不牵引控车的赛道目标（青色虚框 + [SCAN]）
          * "IGNORE" : 测定范围内赛道白线外干扰物，走廊门控屏蔽、绝不牵引（浅灰虚框 + [IGN]）
    """
    if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
        return frame

    vis = frame.copy()
    h, w = vis.shape[:2]
    cx = w // 2
    aim_x = float(cx if target_x is None else target_x)

    # 1. 半透明弯曲蓝色 AR 牵引走廊（压线预警时变橙红色！）
    y_bot = h - 1
    y_top = int(h * 0.50)
    steps = 14
    left_pts = []
    right_pts = []
    center_pts = []

    bend_px = float(steer_deg) * 3.8 + (aim_x - cx) * 0.45
    for i in range(steps + 1):
        t = i / float(steps)
        y = int(round(y_bot - t * (y_bot - y_top)))
        half_w = 72.0 * (1.0 - t) + 14.0 * t
        curve_x = cx + bend_px * (t ** 1.65)
        left_pts.append([int(round(curve_x - half_w)), y])
        right_pts.append([int(round(curve_x + half_w)), y])
        center_pts.append((int(round(curve_x)), y))

    poly = np.array(left_pts + right_pts[::-1], dtype=np.int32)
    fill_col = (40, 85, 245) if warn_edge else (235, 115, 55)
    edge_col = (70, 140, 255) if warn_edge else (255, 165, 95)

    overlay = vis.copy()
    cv2.fillPoly(overlay, [poly], fill_col)
    cv2.addWeighted(overlay, 0.38, vis, 0.62, 0.0, vis)
    cv2.polylines(vis, [np.array(left_pts, dtype=np.int32)], False, edge_col, 2, cv2.LINE_AA)
    cv2.polylines(vis, [np.array(right_pts, dtype=np.int32)], False, edge_col, 2, cv2.LINE_AA)

    # 2. 白色圆环预瞄准星（钉在轨迹 t ≈ 0.38 前瞻点上）
    aim_idx = int(steps * 0.38)
    ax, ay = center_pts[aim_idx]
    cv2.circle(vis, (ax, ay), 10, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(vis, (ax, ay), 2, (255, 255, 255), -1, cv2.LINE_AA)

    # 3. 测定范围内物体统一瞄准框 + 测距标签（先画 IGNORE/SCAN，再画 ACTIVE 防遮挡）
    drawn_active_cone = False
    targets = range_targets or []
    order = {"IGNORE": 0, "SCAN": 1, "ACTIVE": 2}
    for item in sorted(targets, key=lambda d: order.get(d.get("role", "SCAN"), 1)):
        x1, y1, x2, y2 = [int(v) for v in item["box"]]
        x1, y1 = max(2, x1), max(2, y1)
        x2, y2 = min(w - 2, x2), min(h - 2, y2)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            continue
        role = item.get("role", "SCAN")
        dist_m = float(item.get("dist_m", 0.0))
        lbl = str(item.get("label", "OBJ"))

        if role == "ACTIVE":
            if lbl == "CONE":
                drawn_active_cone = True
            cv2.rectangle(vis, (x1, y1), (x2, y2), (55, 185, 255), 2, cv2.LINE_AA)
            _draw_label_box(vis, f"{lbl} {dist_m:.2f}m", x1, y1 - 4, text_color=(70, 225, 255), scale=0.50)
        elif role == "SCAN":
            _draw_dashed_rect(vis, (x1, y1), (x2, y2), (245, 215, 70), thickness=1, dash=5)
            _draw_label_box(vis, f"{lbl} {dist_m:.2f}m [SCAN]", x1, y1 - 4, text_color=(245, 225, 110), scale=0.42)
        else:
            _draw_dashed_rect(vis, (x1, y1), (x2, y2), (165, 175, 185), thickness=1, dash=4)
            _draw_label_box(vis, f"{lbl} {dist_m:.2f}m [IGN]", x1, y1 - 4, text_color=(185, 195, 205), scale=0.40)

    # 兜底：若未传 range_targets 但传入了单桶检测结果，仍绘制当前控车锥桶框
    if cone is not None and not drawn_active_cone:
        ccx = int(cone["cx"])
        cby = int(cone["bottom_y"])
        area = float(cone.get("area", 300.0))
        box_h = max(22, min(68, int(math.sqrt(area * 2.1))))
        box_w = max(18, int(box_h * 0.88))
        x1, y1 = max(2, ccx - box_w // 2), max(2, cby - box_h)
        x2, y2 = min(w - 2, ccx + box_w // 2), min(h - 2, cby)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (55, 185, 255), 2, cv2.LINE_AA)
        dist_m = estimate_ground_dist_m(cby)
        _draw_label_box(vis, f"CONE {dist_m:.2f}m", x1, y1 - 4, text_color=(70, 225, 255))

    # 4. 斑马线停距参考线 & 测距提示
    if zebra_bottom_y >= 250 and stage == "STAGE_2_ZEBRA":
        z_dist = estimate_ground_dist_m(zebra_bottom_y)
        cv2.line(vis, (130, zebra_bottom_y), (w - 130, zebra_bottom_y), (80, 255, 160), 2, cv2.LINE_AA)
        _draw_label_box(vis, f"ZEBRA {z_dist:.2f}m", 136, zebra_bottom_y - 6, text_color=(110, 255, 165))

    # 5. 左上角范围感知角标（明确标注测定范围，绝不等于牵引控车）
    r_min, r_max = scan_range_m
    _draw_label_box(vis, f"RANGE {r_min:.1f}-{r_max:.1f}m | OBJ:{len(targets)}", 10, 22, text_color=(160, 230, 255), scale=0.45)

    if parking_slot and stage in ("STAGE_5_PARKING", "STAGE_6_FINISH"):
        _draw_label_box(vis, f"PARK SLOT: {parking_slot}", 10, 46, text_color=(90, 255, 150), scale=0.48)

    return vis


def draw_gimbal_ar_hud(
    frame,
    traffic_state: str = "OFF",
    traffic_dist_m: float = None,
    gimbal_pitch: float = 0.0,
    stage: str = "",
    lamp_circles: tuple = None,
    qr_box: tuple = None,
):
    """
    在云台副摄画面副本上叠加红绿灯圆环锁定 + 测距/几何比例标签 + 扫码瞄准框。
    支持传入动态 3D 投影/检测得到的 lamp_circles=(centers, r_lamp) 与 qr_box=(x1,y1,x2,y2)。
    """
    if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
        return frame

    vis = frame.copy()
    h, w = vis.shape[:2]

    # 画面中下方白色圆环预瞄准星
    cv2.circle(vis, (w // 2, int(h * 0.78)), 9, (255, 255, 255), 2, cv2.LINE_AA)

    # 1. 红绿灯阶段：真实赛场横排三灯圆环套圈 + 顶部黑底金字 "LAMP red 0.71m | d/r=3.21"
    if traffic_dist_m is not None and 0.0 <= traffic_dist_m <= 4.5 and gimbal_pitch >= 15.0:
        if lamp_circles is not None and len(lamp_circles) == 2 and len(lamp_circles[0]) == 3:
            centers, r_base = lamp_circles
            r_base = max(6, int(round(r_base)))
            c_r, c_y, c_g = centers
            d_px = math.hypot(c_y[0] - c_r[0], c_y[1] - c_r[1])
            geom_ratio = d_px / max(1.0, float(r_base))
        else:
            c_r, c_y, c_g = (230, 103), (320, 103), (410, 103)
            r_base = 28
            geom_ratio = 90.0 / 28.0

        red_r = r_base + (4 if traffic_state == "RED" else 1)
        grn_r = r_base + (4 if traffic_state == "GREEN" else 1)
        cv2.circle(vis, c_r, red_r, (40, 60, 255), 3 if traffic_state == "RED" else 2, cv2.LINE_AA)
        cv2.circle(vis, c_y, r_base + 1, (35, 205, 245), 1, cv2.LINE_AA)
        cv2.circle(vis, c_g, grn_r, (60, 240, 80), 3 if traffic_state == "GREEN" else 2, cv2.LINE_AA)

        state_txt = traffic_state.lower() if traffic_state != "OFF" else "none"
        lbl_x = max(8, min(w - 260, c_r[0] - r_base))
        lbl_y = max(24, c_y[1] - r_base - 18)
        _draw_label_box(
            vis,
            f"LAMP {state_txt} {traffic_dist_m:.2f}m | d/r={geom_ratio:.2f}",
            lbl_x,
            lbl_y,
            text_color=(70, 230, 255),
        )

    # 2. 4 号停车区 FINISH：绿色四角高清二维码瞄准框
    if stage == "STAGE_6_FINISH" and gimbal_pitch <= -15.0:
        if qr_box is not None and len(qr_box) == 4:
            x1, y1, x2, y2 = [int(v) for v in qr_box]
            x1, y1 = max(6, x1 - 8), max(6, y1 - 8)
            x2, y2 = min(w - 6, x2 + 8), min(h - 6, y2 + 8)
        else:
            x1, y1, x2, y2 = 212, 132, 428, 348
        corner = max(14, min(28, (x2 - x1) // 6))
        col = (70, 255, 110)
        for (px, py, dx, dy) in [
            (x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)
        ]:
            cv2.line(vis, (px, py), (px + dx * corner, py), col, 3, cv2.LINE_AA)
            cv2.line(vis, (px, py), (px, py + dy * corner), col, 3, cv2.LINE_AA)
        _draw_label_box(vis, "QR LOCKED | 1080P@4FPS | 0.01 RMB", max(8, x1 - 20), max(22, y1 - 12), text_color=(100, 255, 140))

    return vis
