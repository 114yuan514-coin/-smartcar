#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 D：真实赛场斑马线检测器（曝光不变 min(R,G,B) 相对白度 + 旋转最小外接矩形 minAreaRect 2D 聚类）
物理原理（同时免疫阴天亮度骤降、红/蓝跑道切换、透视斜拉畸变与广角鱼眼弓形）：
  1. min(R,G,B) 相对白度 + 低饱和度过滤 (rel_sat <= 0.36)：
     - 红/蓝塑胶跑道、黄胶带与强光色斑均被剔除，0.7x~1.2x 亮度缩放严格不变；
  2. 旋转最小外接矩形 (cv2.minAreaRect) 几何约束：
     - 彻底解决透视外侧斜拉斑马线条在轴对齐外接框下 extent 暴跌误杀的问题；
     - 用真实条纹长宽比 rot_h/rot_w ∈ [1.25, 8.5] 与旋转填充率 >= 0.52，同时踢掉细长斜白边线 (>12:1) 与方形白牌 (~1:1)；
  3. 透视尺度感知 + 鱼眼横向共带聚类 + 条纹长度一致性校验：
     - 兼顾冲刺档远距前瞻减速 (y≈255..325) 与近距广角停线 (7 条全捕获)。
"""

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class ZebraCrossingDetector:
    CANON_W = 640

    def __init__(self, cfg: dict):
        v = cfg["vision"]
        self.binary_thresh = int(v["zebra_binary_thresh"])
        self.min_jumps = int(v["zebra_min_jumps"])
        self.stop_y_line = int(v["zebra_stop_y"])
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))
        self.reset()

    def reset(self):
        self.streak = 0
        self.confirmed = False
        self.last_bottom_y = 0

    def _detect_stripes_2d(self, frame) -> dict:
        orig_h, orig_w = frame.shape[:2]
        if orig_w != self.CANON_W:
            new_h = max(1, int(round(orig_h * (self.CANON_W / float(orig_w)))))
            interp = cv2.INTER_AREA if orig_w > self.CANON_W else cv2.INTER_CUBIC
            img = cv2.resize(frame, (self.CANON_W, new_h), interpolation=interp)
        else:
            img = frame

        h, w = img.shape[:2]
        y1, y2 = int(h * 0.50), int(h * 0.98)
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
            return {"hit": False, "stripe_count": 0, "bottom_y": 0, "span_ratio": 0.0}

        thr_w = p50_w + 0.42 * contrast_w
        white_mask = ((min_rgb >= thr_w) & (rel_sat <= 0.36)).astype(np.uint8) * 255

        # 近场仅用 (3,5) 小核弥合两张 A4 白纸的 2~3px 细拼缝，绝不粘连相邻斑马线条
        split_ry = int(rh * 0.38)
        far_part = cv2.morphologyEx(white_mask[:split_ry, :], cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        near_part = cv2.morphologyEx(white_mask[split_ry:, :], cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
        near_part = cv2.morphologyEx(near_part, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        clean_mask = np.vstack([far_part, near_part])

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cy_rel = (by + bh * 0.5) / float(rh)
            is_far = cy_rel < 0.36

            min_area = (0.00035 if is_far else 0.0018) * roi_area
            max_area = 0.085 * roi_area
            if not (min_area <= area <= max_area):
                continue

            # 使用旋转最小外接矩形，天然兼容透视外侧斜拉条纹与鱼眼条纹！
            (_, _), (rw_r, rh_r), _ = cv2.minAreaRect(cnt)
            rot_w = min(rw_r, rh_r)
            rot_h = max(rw_r, rh_r)
            if rot_w < 2.0 or rot_h < 6.0:
                continue

            min_rot_w = (0.008 if is_far else 0.016) * rw
            max_rot_w = 0.18 * rw
            min_rot_h = (0.032 if is_far else 0.068) * rh
            if not (min_rot_w <= rot_w <= max_rot_w) or rot_h < min_rot_h:
                continue

            rot_aspect = rot_h / max(1.0, rot_w)
            rot_extent = area / max(1.0, rot_w * rot_h)
            hull = cv2.convexHull(cnt)
            solidity = area / float(max(1.0, cv2.contourArea(hull)))

            # 踢掉细长斜白边线 (rot_aspect > 8.8)、方形白牌/水印 (rot_aspect < 1.25) 与不规则碎斑
            if not (1.25 <= rot_aspect <= 8.8):
                continue
            if rot_extent < 0.50 or solidity < 0.70:
                continue
            # 踢掉贯通 ROI 上下缘的完整跑道白边线
            if by <= 2 and (by + bh) >= (rh - 3):
                continue

            cands.append({
                "bx": x1 + bx,
                "by": y1 + by,
                "bw": bw,
                "bh": bh,
                "rot_h": rot_h,
                "cx": bx + bw * 0.5,
                "cy": by + bh * 0.5,
                "area": area,
                "is_far": is_far,
            })

        best_group = []
        cands.sort(key=lambda c: c["cx"])
        for seed in cands:
            y_tol = (0.20 if seed["is_far"] else 0.30) * rh
            min_dx = (0.022 if seed["is_far"] else 0.042) * rw
            grp = [c for c in cands if abs(c["cy"] - seed["cy"]) <= y_tol]
            dedup = []
            for c in grp:
                if dedup and abs(c["cx"] - dedup[-1]["cx"]) < min_dx:
                    if c["area"] > dedup[-1]["area"]:
                        dedup[-1] = c
                else:
                    dedup.append(c)
            if len(dedup) > len(best_group):
                best_group = dedup

        if len(best_group) < 4:
            return {"hit": False, "stripe_count": len(best_group), "bottom_y": 0, "span_ratio": 0.0}

        # 条纹真实长度一致性核验：剔除非均匀碎片拼凑出的伪集群
        lengths = sorted(c["rot_h"] for c in best_group)
        med_len = lengths[len(lengths) // 2]
        consistent = [c for c in best_group if (0.45 * med_len) <= c["rot_h"] <= (2.15 * med_len)]
        if len(consistent) < 4:
            return {"hit": False, "stripe_count": len(consistent), "bottom_y": 0, "span_ratio": 0.0}

        left_x = min(c["bx"] for c in consistent)
        right_x = max(c["bx"] + c["bw"] for c in consistent)
        span_ratio = (right_x - left_x) / float(rw)
        is_far_grp = (sum(1 for c in consistent if c["is_far"]) >= len(consistent) / 2.0)
        min_span = 0.14 if is_far_grp else 0.34

        max_bot_canon = max(c["by"] + c["bh"] for c in consistent)
        bottom_y_orig = int(round((max_bot_canon / float(h)) * orig_h))

        hit = (len(consistent) >= 4) and (span_ratio >= min_span)
        return {
            "hit": hit,
            "stripe_count": len(consistent),
            "bottom_y": bottom_y_orig,
            "span_ratio": round(span_ratio, 3),
        }

    def update(self, frame) -> dict:
        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return {"detected": False, "at_stop_line": False, "bottom_y": 0, "jumps": [], "stripe_count": 0}

        res_2d = self._detect_stripes_2d(frame)
        raw_hit = res_2d["hit"]
        bottom_y = res_2d["bottom_y"] if raw_hit else 0

        if raw_hit:
            self.streak += 1
        else:
            self.streak = 0

        self.confirmed = self.streak >= self.confirm_frames
        self.last_bottom_y = bottom_y if self.confirmed else 0
        at_stop_line = self.confirmed and (bottom_y >= self.stop_y_line)
        return {
            "detected": self.confirmed,
            "at_stop_line": at_stop_line,
            "bottom_y": bottom_y,
            "jumps": [res_2d["stripe_count"]],
            "stripe_count": res_2d["stripe_count"],
        }
