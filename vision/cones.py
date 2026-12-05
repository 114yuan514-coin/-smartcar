#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关 F：8cm 反色双锥桶（<=3m）最近目标锁定 + 白线安全限幅避障
  - 红底跑道找蓝锥桶，蓝底跑道找红锥桶（HSV双段）；
  - 双桶同框时严格按 max(bottom_y) 只锁最近 1 桶，绝不求平均！
"""

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class ConeDetector:
    def __init__(self, cfg: dict):
        v = cfg["vision"]
        self.track_color = cfg["track_color"]
        self.track_dir = int(cfg["track_dir"])
        self.img_w = int(cfg["camera"]["width"])
        self.img_center = self.img_w // 2
        self.horizon_y = float(cfg["camera"].get("horizon_y", 215.0))
        self.roi_y1 = int(v.get("cone_roi_y1", 230))
        self.min_area = float(v["cone_min_area"])
        self.max_area = float(v["cone_max_area"])

        self.blue_l = np.array(v["blue_hsv_lower"]) if np is not None else v["blue_hsv_lower"]
        self.blue_h = np.array(v["blue_hsv_upper"]) if np is not None else v["blue_hsv_upper"]
        self.red_l1 = np.array(v["red_hsv_lower1"]) if np is not None else v["red_hsv_lower1"]
        self.red_h1 = np.array(v["red_hsv_upper1"]) if np is not None else v["red_hsv_upper1"]
        self.red_l2 = np.array(v["red_hsv_lower2"]) if np is not None else v["red_hsv_lower2"]
        self.red_h2 = np.array(v["red_hsv_upper2"]) if np is not None else v["red_hsv_upper2"]

    def _corridor_at_y(self, y_px: float, left_line_x=None, right_line_x=None, row_edges=None) -> tuple:
        """
        按真实透视斜率计算目标底边 y_px 处的本道左右白线像素边界！
        彻底杜绝“用底行 y=380 的宽走廊去放行远行 y=265 处隔壁道锥桶/路边蓝板”的透视漏网误判。
        """
        if row_edges and len(row_edges) >= 2:
            y0, l0, r0 = row_edges[0]
            y1, l1, r1 = row_edges[-1]
            if abs(y1 - y0) >= 10.0:
                t = (float(y_px) - y0) / (y1 - y0)
                lx_y = l0 + (l1 - l0) * t
                rx_y = r0 + (r1 - r0) * t
                if rx_y > lx_y + 30.0:
                    return lx_y + 6.0, rx_y - 6.0

        # 兜底：无多行边线时按 JSON 标定地平线 horizon_y 线性透视缩放
        y_hor = self.horizon_y
        scale = max(0.24, min(1.35, (float(y_px) - y_hor) / max(40.0, 380.0 - y_hor)))
        if left_line_x is not None and right_line_x is not None and right_line_x > left_line_x + 60:
            ctr = 0.5 * (float(left_line_x) + float(right_line_x))
            hw = 0.5 * (float(right_line_x) - float(left_line_x)) * scale
            return ctr - hw + 6.0, ctr + hw - 6.0
        hw = 175.0 * scale
        return self.img_center - hw + 6.0, self.img_center + hw - 6.0

    def detect_nearest(self, frame, left_line_x=None, right_line_x=None, row_edges=None, npu_cone_boxes=None):
        """
        在下半截赛道 ROI 检测反色 8cm 小锥桶，按最大 bottom_y 返回最近 1 个目标。
        支持直接融合实车 NPU(YOLO) 锥桶检测框；内置“透视本道走廊门控”100% 屏蔽隔壁道干扰物！
        """
        if npu_cone_boxes:
            nearest = None
            for x1, y1, x2, y2 in npu_cone_boxes:
                cx = int(round(0.5 * (float(x1) + float(x2))))
                bottom_y = int(round(float(y2)))
                area = max(1.0, (float(x2) - float(x1)) * (float(y2) - float(y1)))
                corridor_l, corridor_r = self._corridor_at_y(
                    bottom_y, left_line_x=left_line_x, right_line_x=right_line_x, row_edges=row_edges
                )
                if not (corridor_l <= cx <= corridor_r):
                    continue
                if nearest is None or bottom_y > nearest["bottom_y"]:
                    nearest = {"cx": cx, "bottom_y": bottom_y, "area": area}
            if nearest is not None:
                return nearest

        if frame is None or getattr(frame, "size", 0) == 0 or cv2 is None or np is None:
            return None

        roi_y1, roi_y2 = self.roi_y1, min(460, frame.shape[0])
        roi = frame[roi_y1:roi_y2, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        if self.track_color == "red":
            mask = cv2.inRange(hsv, self.blue_l, self.blue_h)
        else:
            mask = cv2.bitwise_or(
                cv2.inRange(hsv, self.red_l1, self.red_h1),
                cv2.inRange(hsv, self.red_l2, self.red_h2),
            )
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        nearest = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not (self.min_area <= area <= self.max_area):
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect = h / max(w, 1)
            if not (0.5 <= aspect <= 2.5):
                continue
            cx = x + w // 2
            bottom_y = y + h + roi_y1
            corridor_l, corridor_r = self._corridor_at_y(
                bottom_y, left_line_x=left_line_x, right_line_x=right_line_x, row_edges=row_edges
            )
            if not (corridor_l <= cx <= corridor_r):
                continue
            if nearest is None or bottom_y > nearest["bottom_y"]:
                nearest = {"cx": cx, "bottom_y": bottom_y, "area": area}
        return nearest

    def choose_avoid_side(self, cone: dict, lane_center_x: float = None) -> int:
        """为单只锥桶锁定一次绕行侧（+1=从右侧绕，-1=从左侧绕），相对真实车道中心判定绝不反号。"""
        if cone is None:
            return 1 if self.track_dir >= 0 else -1
        ref_x = float(self.img_center if lane_center_x is None else lane_center_x)
        cx = float(cone["cx"])
        if abs(cx - ref_x) <= 6.0:
            return 1 if self.track_dir >= 0 else -1
        return 1 if cx < ref_x else -1

    def compute_avoid_target_x(self, cone: dict, left_line_x=None, right_line_x=None,
                               margin_px: int = 105, locked_side: int = None,
                               lane_center_x: float = None) -> float:
        """计算绕行目标 x 坐标，并严格受外侧白边线安全限幅（防绕桶压白线 +10s/+50s）。"""
        if cone is None:
            return float(self.img_center)

        cx = cone["cx"]
        side = self.choose_avoid_side(cone, lane_center_x=lane_center_x) if locked_side is None else (1 if locked_side >= 0 else -1)
        if side > 0:
            # 锁定走右侧安全通道绕行（防近距回打或中线抖动翻车）
            raw_target = max(self.img_center + 70.0, cx + 115.0)
        else:
            # 锁定走左侧安全通道绕行
            raw_target = min(self.img_center - 70.0, cx - 115.0)

        min_x = (left_line_x + margin_px) if left_line_x is not None else 110.0
        max_x = (right_line_x - margin_px) if right_line_x is not None else float(self.img_w - 110)
        if min_x > max_x:
            return float((min_x + max_x) / 2.0)
        return max(min_x, min(max_x, raw_target))
