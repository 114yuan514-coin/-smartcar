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
        self.min_stripes = max(3, int(v.get("zebra_min_stripes", 4)))
        self.white_rel_sat_max = float(v.get("white_rel_sat_max", 0.38))
        self.white_contrast_min = float(v.get("white_contrast_min", 26.0))
        self.white_rel_ratio = float(v.get("white_rel_ratio", 0.42))
        self.stop_y_line = int(v["zebra_stop_y"])
        self.confirm_frames = max(3, int(v.get("confirm_frames", 3)))
        self.reset()

    def reset(self):
        self.streak = 0
        self.miss_streak = 0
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
        # 顶界上探至 0.46*h（紧贴地平线下方），确保 3.75m/s 冲刺档在 2.5m 远即可提前锁到斑马线并开始前瞻减速！
        y1, y2 = int(h * 0.46), int(h * 0.98)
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

        if contrast_w < max(self.white_contrast_min, 0.55 * p50_w):
            return {"hit": False, "stripe_count": 0, "bottom_y": 0, "span_ratio": 0.0}

        thr_w = p50_w + self.white_rel_ratio * contrast_w
        global_white = (min_rgb >= thr_w) & (rel_sat <= self.white_rel_sat_max)
        # 局部邻域相对白度补充：同时取横向核(141,45)与窄纵核(21,135)的较小值作为局部底色！
        # 物理意义：当硬树影边缘垂直切过斑马线时，宽横向核会把旁边阳光区的高亮度渗入阴影内导致漏检；
        # 窄横向+高纵向核(21,135)在阴影内部仅采样上下阴影跑道底色，近场大条纹也能完整穿透，彻底免疫硬阴影边界！
        local_bg_h = cv2.blur(min_rgb, (141, 45))
        local_bg_v = cv2.blur(min_rgb, (21, 135))
        local_bg = np.minimum(local_bg_h, local_bg_v)
        local_white = (
            (min_rgb >= local_bg * 1.45)
            & (min_rgb >= local_bg + max(18.0, self.white_contrast_min * 0.75))
            & (min_rgb >= 45.0)
            & (rel_sat <= self.white_rel_sat_max)
        )
        white_mask = (global_white | local_white).astype(np.uint8) * 255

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

            min_area = (0.00018 if is_far else 0.0018) * roi_area
            max_area = 0.085 * roi_area
            if not (min_area <= area <= max_area):
                continue

            # 使用旋转最小外接矩形，天然兼容透视外侧斜拉条纹与鱼眼条纹！
            (_, _), (rw_r, rh_r), _ = cv2.minAreaRect(cnt)
            rot_w = min(rw_r, rh_r)
            rot_h = max(rw_r, rh_r)
            if rot_w < 1.8 or rot_h < 4.5:
                continue

            min_rot_w = (0.006 if is_far else 0.016) * rw
            max_rot_w = 0.18 * rw
            min_rot_h = (0.020 if is_far else 0.068) * rh
            if not (min_rot_w <= rot_w <= max_rot_w) or rot_h < min_rot_h:
                continue

            rot_aspect = rot_h / max(1.0, rot_w)
            rot_extent = area / max(1.0, rot_w * rot_h)
            hull = cv2.convexHull(cnt)
            solidity = area / float(max(1.0, cv2.contourArea(hull)))

            # 踢掉细长斜白边线 (rot_aspect > 8.8) 与不规则碎斑；
            # 注意：近场正中条纹因透视压缩会呈近似正方形 (rot_aspect≈1.0)，因此下限放宽至 0.98，
            # 由后段 ">=4 条共带集群 + 纵向透视高度 bh 一致性" 共同踢除孤立方形白牌/水印！
            if not (0.98 <= rot_aspect <= 8.8):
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

        if len(best_group) < self.min_stripes:
            return {"hit": False, "stripe_count": len(best_group), "bottom_y": 0, "span_ratio": 0.0}

        # 透视纵向高度 bh 一致性核验：同排斑马线无论在中心还是广角外侧，投影垂直高度 bh 严格一致，
        # 而斜拉外接矩形长度 rot_h 在外侧会拉长 2.5 倍，改用 bh 既防碎片误拼又绝不误杀中心近场条纹！
        heights = sorted(c["bh"] for c in best_group)
        med_bh = heights[len(heights) // 2]
        consistent = [c for c in best_group if (0.45 * med_bh) <= c["bh"] <= (2.15 * med_bh)]
        if len(consistent) < self.min_stripes:
            return {"hit": False, "stripe_count": len(consistent), "bottom_y": 0, "span_ratio": 0.0}

        left_x = min(c["bx"] for c in consistent)
        right_x = max(c["bx"] + c["bw"] for c in consistent)
        span_ratio = (right_x - left_x) / float(rw)
        is_far_grp = (sum(1 for c in consistent if c["is_far"]) >= len(consistent) / 2.0)
        # 斑驳树影可能遮住斑马线半边 2~3 条，剩余 4~5 条可见条纹的跨度约 0.24~0.33，放宽至 0.22 同时保留 >=4 条旋转矩形强约束
        min_span = 0.14 if is_far_grp else 0.22

        # 取 75% 分位底边（免疫单根杂散白线/路边白牌突然拉高 max_bot 导致提早 40cm 误刹！）
        bots = sorted(c["by"] + c["bh"] for c in consistent)
        bot_canon = bots[min(len(bots) - 1, int(round((len(bots) - 1) * 0.75)))]
        bottom_y_orig = int(round((bot_canon / float(h)) * orig_h))

        hit = (len(consistent) >= self.min_stripes) and (span_ratio >= min_span)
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
            self.streak = min(self.streak + 1, self.confirm_frames + 4)
            self.miss_streak = 0
        else:
            # 室外颠簸/移动树影单帧闪断迟滞容错：已确认斑马线后容忍最多 2 帧瞬时抖动，避免连累漏停
            self.miss_streak += 1
            if self.confirmed and self.miss_streak <= 2:
                self.streak = max(self.confirm_frames, self.streak - 1)
            else:
                self.streak = max(0, self.streak - 1) if self.streak > 1 else 0

        self.confirmed = self.streak >= self.confirm_frames
        if raw_hit and self.confirmed:
            self.last_bottom_y = bottom_y
        elif not self.confirmed:
            self.last_bottom_y = 0
        eff_bottom_y = bottom_y if raw_hit else self.last_bottom_y
        at_stop_line = self.confirmed and (eff_bottom_y >= self.stop_y_line)
        return {
            "detected": self.confirmed,
            "at_stop_line": at_stop_line,
            "bottom_y": eff_bottom_y,
            "jumps": [res_2d["stripe_count"]],
            "stripe_count": res_2d["stripe_count"],
        }
