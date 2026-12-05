#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
透视投影双摄合成渲染器 + 2D 鸟瞰仪表盘（零 GPU 依赖，VMware CPU 轻松 >60FPS）
将 RaceWorld 物理场景实时渲染为 640x480 BGR 真实像素帧，直接送入 smartcar_2026/vision/ 全部检测器！
"""

import math
import cv2
import numpy as np


class SyntheticCameraRenderer:
    IMG_W = 640
    IMG_H = 480
    Y_HORIZON = 215
    K_Y = 78.75      # 标定：车头距斑马线 21cm 时 dx=0.45m -> v = 215 + 78.75/0.45 = 390 (精准<30cm停距)
    K_X = 1.94       # 标定：v=350 时半道宽 0.61m -> 160px，左右白线恰在 x=160 & x=480
    CAM_BACK_OFFSET_M = 0.035  # 相对车辆质心的等效相机前向投影偏置 (pt_s - bumper_s + 0.24)

    def _project(self, world, pt_s: float, pt_d: float):
        """将赛道坐标 (pt_s, pt_d) 透视投影到前摄像素 (u, v)，不可见返回 None。"""
        car = world.car
        dx = pt_s - car.s + self.CAM_BACK_OFFSET_M
        if dx <= 0.16 or dx > 7.0:
            return None
        # 考虑前方弯道曲率引起的道路横向偏移
        curve_shift = 0.5 * world.curvature_at(car.s) * (dx ** 2)
        dy = (pt_d + curve_shift) - car.d

        cos_p = math.cos(car.psi)
        sin_p = math.sin(car.psi)
        x_cam = dx * cos_p + dy * sin_p
        y_cam = -dx * sin_p + dy * cos_p
        if x_cam <= 0.16:
            return None

        v = self.Y_HORIZON + self.K_Y / x_cam
        if v < self.Y_HORIZON + 2 or v > self.IMG_H + 140:
            return None
        u = (self.IMG_W // 2) + y_cam * (v - self.Y_HORIZON) * self.K_X
        return int(round(u)), int(round(v)), x_cam

    def _apply_lighting(self, img, lighting: str):
        """模拟正午晴天 / 阴天树荫 / 斜逆光强反光三种室外光照环境。"""
        if lighting == "cloudy":
            out = (img.astype(np.float32) * 0.80).clip(0, 255).astype(np.uint8)
            return out
        if lighting == "glare":
            out = img.astype(np.float32)
            # 模拟正午斜逆光路面镜面泛白（只加在地面，考验 config_glare.json 高阈值！）
            out[245:315, 180:460] = np.clip(out[245:315, 180:460] + 45.0, 0, 255)
            return out.astype(np.uint8)
        return img

    def render_front(self, world) -> np.ndarray:
        """渲染前视摄像头 640x480 BGR 画面（含白线/隔壁道/蓝挡板/斑马线/反色锥桶/黄胶带停车区）。"""
        frame = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)

        # 1. 天空与跑道底色
        frame[0 : self.Y_HORIZON, :] = (210, 200, 190)
        frame[0:55, :] = (232, 182, 122)  # 顶部蓝天（考验蓝挡板 ROI 不切到最顶）
        if world.track_color == "red":
            track_bgr = (55, 65, 165)     # 砖红塑胶跑道
            cone_bgr = (220, 90, 20)      # 反色：蓝色 8cm 锥桶
        else:
            track_bgr = (195, 115, 35)    # 蓝色塑胶跑道
            cone_bgr = (20, 30, 230)      # 反色：红色 8cm 锥桶
        frame[self.Y_HORIZON : self.IMG_H, :] = track_bgr

        car = world.car

        # 2. 画自己跑道白线 + 隔壁道干扰白线（分段采样真实反映弯道）
        lane_offsets = [
            (-world.lane_half_width * 3.0, 6),   # 左隔壁道白线（测试中心扫描防干扰）
            (-world.lane_half_width, 10),        # 本道左白线
            (+world.lane_half_width, 10),        # 本道右白线
            (+world.lane_half_width * 3.0, 6),   # 右隔壁道白线
        ]
        s_samples = [car.s - 0.12 + i * 0.16 for i in range(36)]
        for lat_d, thickness in lane_offsets:
            pts = []
            for ps in s_samples:
                proj = self._project(world, ps, lat_d)
                if proj is not None:
                    pts.append((proj[0], proj[1]))
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], (246, 246, 246), thickness)

        # 3. 2 号程序切换区黄框（s = 5.0 ~ 6.6m）
        if car.s < world.zone2_end + 0.5:
            for ps in (world.zone2_start, world.zone2_end):
                p1 = self._project(world, ps, -world.lane_half_width)
                p2 = self._project(world, ps, +world.lane_half_width)
                if p1 and p2:
                    cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (20, 225, 240), 10)

        # 4. 斑马线（7 条纵向 A4 白纸条纹，还原真实赛场第一视角）
        if world.zebra_start - 4.5 <= car.s <= world.zebra_end + 0.2:
            stripe_centers = [-0.48, -0.32, -0.16, 0.00, +0.16, +0.32, +0.48]
            half_sw = 0.040
            for sc in stripe_centers:
                p_fl = self._project(world, world.zebra_start, sc - half_sw)
                p_fr = self._project(world, world.zebra_start, sc + half_sw)
                p_bl = self._project(world, world.zebra_end, sc - half_sw)
                p_br = self._project(world, world.zebra_end, sc + half_sw)
                if p_fl and p_fr and p_bl and p_br:
                    poly = np.array([
                        [p_fl[0], p_fl[1]],
                        [p_fr[0], p_fr[1]],
                        [p_br[0], p_br[1]],
                        [p_bl[0], p_bl[1]],
                    ], dtype=np.int32)
                    cv2.fillPoly(frame, [poly], (252, 252, 252))

        # 4.5 赛道旁随机干扰项投影渲染（真实投射进前摄像素，考验本道走廊抗干扰过滤！）
        dist_draw = []
        for item in getattr(world, "distractors", []):
            proj = self._project(world, item["s"], item["d"])
            if proj is not None:
                dist_draw.append((proj[2], proj[0], proj[1], item))
        for x_cam, u, v_bot, item in sorted(dist_draw, reverse=True):
            if not (-60 <= u <= self.IMG_W + 60 and 220 <= v_bot <= 475):
                continue
            kind = item["kind"]
            if kind == "neighbor_cone":
                h_px = max(18, min(50, int(34.0 / max(x_cam, 0.4))))
                w_px = max(16, int(h_px * 0.9))
                pts = np.array([[u, v_bot - h_px], [u - w_px // 2, v_bot], [u + w_px // 2, v_bot]], dtype=np.int32)
                cv2.fillPoly(frame, [pts], cone_bgr)
            elif kind == "side_blue_board":
                h_px = max(24, min(95, int(68.0 / max(x_cam, 0.5))))
                w_px = int(h_px * 1.1)
                cv2.rectangle(frame, (u - w_px // 2, v_bot - h_px), (u + w_px // 2, v_bot), (220, 95, 20), -1)
            elif kind.startswith("spectator_"):
                h_px = max(36, min(145, int(115.0 / max(x_cam, 0.7))))
                w_px = max(16, int(h_px * 0.36))
                shirt = (220, 95, 20) if kind == "spectator_blue" else (
                    (25, 35, 230) if kind == "spectator_red" else (25, 215, 235)
                )
                cv2.rectangle(frame, (u - w_px // 2, v_bot - h_px), (u + w_px // 2, v_bot - h_px // 3), shirt, -1)
                cv2.rectangle(frame, (u - w_px // 3, v_bot - h_px // 3), (u + w_px // 3, v_bot), (45, 45, 55), -1)
                cv2.circle(frame, (u, max(10, v_bot - h_px - w_px // 3)), max(4, w_px // 3), (175, 200, 235), -1)
            elif kind == "white_sign":
                h_px = max(20, min(70, int(48.0 / max(x_cam, 0.5))))
                w_px = int(h_px * 1.3)
                cv2.rectangle(frame, (u - w_px // 2, v_bot - h_px), (u + w_px // 2, v_bot), (242, 242, 242), -1)
            elif kind == "tree":
                h_px = max(55, min(195, int(165.0 / max(x_cam, 0.9))))
                r_px = max(16, int(h_px * 0.34))
                cv2.rectangle(frame, (u - max(4, r_px // 4), v_bot - h_px // 2), (u + max(4, r_px // 4), v_bot), (40, 68, 105), -1)
                cv2.circle(frame, (u, max(15, v_bot - int(h_px * 0.72))), r_px, (38, 158, 42), -1)
            elif kind in ("red_banner", "yellow_banner"):
                h_px = max(32, min(115, int(92.0 / max(x_cam, 0.7))))
                w_px = max(26, int(h_px * 0.9))
                col = (25, 30, 230) if kind == "red_banner" else (20, 215, 240)
                cv2.rectangle(frame, (u - w_px // 2, v_bot - h_px), (u + w_px // 2, v_bot - int(h_px * 0.45)), col, -1)
            elif kind == "tent":
                h_px = max(50, min(155, int(130.0 / max(x_cam, 0.9))))
                w_px = max(44, int(h_px * 1.25))
                cv2.rectangle(frame, (u - w_px // 2, v_bot - h_px), (u + w_px // 2, v_bot - int(h_px * 0.5)), (215, 115, 35), -1)

        # 5. 8cm 反色双锥桶（从远到近绘制，保证近处遮挡远处）
        cone_draw = []
        for cs, cd in world.cones:
            proj = self._project(world, cs, cd)
            if proj is not None:
                cone_draw.append((proj[2], proj[0], proj[1]))
        for x_cam, u, v_bot in sorted(cone_draw, reverse=True):
            if 225 <= v_bot <= 462:
                h_px = max(20, min(54, int(36.0 / max(x_cam, 0.35))))
                w_px = max(18, int(h_px * 0.90))
                pts = np.array([
                    [u, v_bot - h_px],
                    [u - w_px // 2, v_bot],
                    [u + w_px // 2, v_bot],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [pts], cone_bgr)

        # 6. 4 号黄色胶带停车区 + 随机左/右半格 40x50cm 蓝色挡板
        if car.s >= world.parking_start - 5.0:
            # 入口横向黄色胶带（宽带确保黄像素 >= 1500）
            p_el1 = self._project(world, world.parking_start, -world.lane_half_width)
            p_er1 = self._project(world, world.parking_start, +world.lane_half_width)
            p_el2 = self._project(world, world.parking_start + 0.16, -world.lane_half_width)
            p_er2 = self._project(world, world.parking_start + 0.16, +world.lane_half_width)
            if p_el1 and p_er1 and p_el2 and p_er2:
                poly = np.array([
                    [p_el1[0], p_el1[1]],
                    [p_er1[0], p_er1[1]],
                    [p_er2[0], p_er2[1]],
                    [p_el2[0], p_el2[1]],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [poly], (20, 225, 240))

            # 中间分隔竖向黄胶带
            p_m1 = self._project(world, world.parking_start, 0.0)
            p_m2 = self._project(world, world.parking_end, 0.0)
            if p_m1 and p_m2:
                cv2.line(frame, (p_m1[0], p_m1[1]), (p_m2[0], p_m2[1]), (20, 225, 240), 10)

            # 停车区一侧的 40x50cm 实拍同款折叠大蓝挡板（直立面 + 贴地蓝底舌）
            if world.blocked_slot == "LEFT":
                b_l, b_r = -0.54, -0.06
            else:
                b_l, b_r = +0.06, +0.54
            pb_fl = self._project(world, world.parking_start + 0.08, b_l)
            pb_fr = self._project(world, world.parking_start + 0.08, b_r)
            pb_l = self._project(world, world.parking_start + 0.35, b_l)
            pb_r = self._project(world, world.parking_start + 0.35, b_r)
            if pb_fl and pb_fr and pb_l and pb_r:
                flap = np.array([
                    [pb_fl[0], pb_fl[1]],
                    [pb_fr[0], pb_fr[1]],
                    [pb_r[0], pb_r[1]],
                    [pb_l[0], pb_l[1]],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [flap], (232, 96, 16))
            if pb_l and pb_r:
                bw = abs(pb_r[0] - pb_l[0])
                bh = max(55, int(bw * 1.25))
                x1, x2 = min(pb_l[0], pb_r[0]), max(pb_l[0], pb_r[0])
                y2 = pb_l[1]
                y1 = max(20, y2 - bh)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (235, 95, 15), -1)

        # 7. 2 号区发车 40x50cm 蓝色挡板（距车头 10cm 贴脸遮挡）
        if world.board_active:
            cv2.rectangle(frame, (95, 40), (545, 435), (220, 95, 20), -1)

        return self._apply_lighting(frame, world.lighting)

    def render_gimbal(self, world, pitch_deg: float, stage: str) -> np.ndarray:
        """
        渲染云台副摄像头 640x480 BGR 画面：
          - 抬头 (pitch >= 15°)：拍到 40cm 高度深色红绿灯灯箱 + 干扰绿树叶；
          - 低头 (pitch <= -15°)：4 号停车区拍到清晰收款二维码。
        """
        frame = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)
        frame[0:260, :] = (210, 200, 190)
        frame[260:480, :] = (55, 65, 165) if world.track_color == "red" else (195, 115, 35)

        # 干扰项：左右两侧绿树叶与赛事红横幅（foliage_banners/chaos 组下大幅加重，检验中央灯箱走廊过滤！）
        cv2.circle(frame, (55, 70), 10, (40, 165, 40), -1)
        if getattr(world, "distractor_group", "none") in ("foliage_banners", "chaos"):
            cv2.circle(frame, (80, 95), 42, (38, 195, 42), -1)
            cv2.circle(frame, (565, 85), 45, (35, 200, 45), -1)
            cv2.rectangle(frame, (15, 130), (145, 185), (20, 25, 235), -1)
            cv2.rectangle(frame, (505, 125), (625, 180), (20, 25, 235), -1)

        # 1. 真实赛场同款横排三灯铝型材龙门架 (左红 | 中黄 | 右绿，含彩色塑料灯罩与离散 LED 亮珠)
        dist_tl = world.traffic_light_s - world.car.s
        if 0.0 <= dist_tl <= 4.5 and pitch_deg >= 15.0:
            # 铝型材门架横梁与立柱 + 右侧黑红电池盒
            cv2.rectangle(frame, (118, 148), (522, 160), (205, 210, 215), -1)
            cv2.rectangle(frame, (118, 148), (130, 320), (190, 195, 200), -1)
            cv2.rectangle(frame, (510, 148), (522, 320), (190, 195, 200), -1)
            cv2.rectangle(frame, (466, 134), (498, 148), (32, 32, 36), -1)
            cv2.rectangle(frame, (478, 134), (486, 148), (35, 35, 210), -1)

            # 3:1 炭黑三灯横排灯箱 (w=270, h=90, 圆心距/半径 d/r = 90/28 = 3.21)
            cv2.rectangle(frame, (185, 58), (455, 148), (28, 30, 32), -1)
            cv2.rectangle(frame, (185, 58), (455, 148), (135, 140, 145), 2)

            centers = [(230, 103), (320, 103), (410, 103)]
            r_lamp = 28

            def _draw_led_matrix(cx, cy, bead_col):
                cv2.circle(frame, (cx, cy), 2, bead_col, -1)
                for ring_r, count in ((10, 6), (19, 12)):
                    for k in range(count):
                        ang = (2.0 * math.pi * k) / count
                        bx = int(round(cx + ring_r * math.cos(ang)))
                        by = int(round(cy + ring_r * math.sin(ang)))
                        cv2.circle(frame, (bx, by), 2, bead_col, -1)

            # 即使熄灭也保留真实赛场“太阳晒彩色塑料灯罩”底色，检验无量纲 LED 亮珠提取器不误报！
            red_on = (world.traffic_state == "RED")
            grn_on = (world.traffic_state == "GREEN")
            washed_g = bool(getattr(world, "glare_washed_green", False))

            # 左红灯
            cv2.circle(frame, centers[0], r_lamp, (24, 24, 225) if red_on else (28, 28, 155), -1)
            if red_on:
                _draw_led_matrix(centers[0][0], centers[0][1], (188, 188, 255))

            # 中黄灯（琥珀塑料罩，常灭）
            cv2.circle(frame, centers[1], r_lamp, (22, 142, 205), -1)

            # 右绿灯（支持正午强光晒白泛白绿灯故障注入）
            if grn_on:
                if washed_g:
                    cv2.circle(frame, centers[2], r_lamp, (195, 245, 200), -1)
                    _draw_led_matrix(centers[2][0], centers[2][1], (222, 255, 226))
                else:
                    cv2.circle(frame, centers[2], r_lamp, (30, 155, 34), -1)
                    _draw_led_matrix(centers[2][0], centers[2][1], (190, 255, 198))
            else:
                cv2.circle(frame, centers[2], r_lamp, (26, 112, 28), -1)

            for cx, cy in centers:
                cv2.circle(frame, (cx, cy), r_lamp + 2, (16, 18, 20), 3)

        # 2. 4 号停车区收款二维码（进 FINISH 云台下俯）
        if stage == "STAGE_6_FINISH" and pitch_deg <= -15.0:
            cv2.rectangle(frame, (220, 140), (420, 340), (245, 245, 245), -1)
            # 绘制标准二维码定位回字纹 + 码阵
            for ox, oy in [(235, 155), (365, 155), (235, 285)]:
                cv2.rectangle(frame, (ox, oy), (ox + 40, oy + 40), (15, 15, 15), -1)
                cv2.rectangle(frame, (ox + 7, oy + 7), (ox + 33, oy + 33), (245, 245, 245), -1)
                cv2.rectangle(frame, (ox + 14, oy + 14), (ox + 26, oy + 26), (15, 15, 15), -1)
            for gx in range(290, 360, 14):
                for gy in range(210, 315, 14):
                    if (gx + gy) % 28 == 0:
                        cv2.rectangle(frame, (gx, gy), (gx + 10, gy + 10), (15, 15, 15), -1)
            cv2.putText(frame, "QR 0.01 RMB OK", (238, 365), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)

        return self._apply_lighting(frame, world.lighting)

    def render_dashboard(self, world, front_frame, gimbal_frame, stage: str,
                         speed: float, steer: float, video_profile: str) -> np.ndarray:
        """合成 1120x480 综合仿真仪表盘（左：带 AR 牵引带前摄第一视角；右上：带灯箱套圈云台副摄；右下：鸟瞰赛道+裁判计分）。"""
        from utils.hud_overlay import draw_front_ar_hud, draw_gimbal_ar_hud

        front_vis = draw_front_ar_hud(front_frame, steer_deg=steer, stage=stage)
        gimbal_vis = draw_gimbal_ar_hud(
            gimbal_frame,
            traffic_state=world.traffic_state,
            traffic_dist_m=world.traffic_light_s - world.car.s,
            gimbal_pitch=25.0 if stage == "STAGE_3_TRAFFIC" else (-28.0 if stage == "STAGE_6_FINISH" else 0.0),
            stage=stage,
        )
        canvas = np.full((480, 1120, 3), 26, dtype=np.uint8)
        canvas[0:480, 0:640] = front_vis

        # 叠加前摄信息条
        cv2.rectangle(canvas, (0, 0), (640, 36), (18, 18, 18), -1)
        hud = f"{stage} | s={world.car.s:5.2f}m d={world.car.d:+.2f}m | v={speed:.2f}m/s steer={steer:+.1f}deg"
        cv2.putText(canvas, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 255, 255), 1, cv2.LINE_AA)

        # 右上：云台副摄缩略图 (460x220)
        g_small = cv2.resize(gimbal_vis, (460, 220))
        canvas[10:230, 650:1110] = g_small
        cv2.putText(canvas, f"GIMBAL CAM | stream={video_profile}", (658, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 120), 1, cv2.LINE_AA)

        # 右下：2D 鸟瞰赛道图 + 实时裁判计分板
        panel_x, panel_y = 650, 242
        cv2.rectangle(canvas, (panel_x, panel_y), (1110, 470), (38, 42, 48), -1)

        # 画水平展开赛道条 (s: 0 ~ 33.5m 映射到 x: 668 ~ 1092)
        def to_map(ms, md):
            mx = int(668 + (ms / 33.5) * 424)
            my = int(315 + (md / world.lane_half_width) * 32)
            return mx, my

        bg_col = (55, 65, 155) if world.track_color == "red" else (165, 105, 35)
        cv2.rectangle(canvas, (668, 283), (1092, 347), bg_col, -1)
        cv2.line(canvas, (668, 283), (1092, 283), (240, 240, 240), 2)
        cv2.line(canvas, (668, 347), (1092, 347), (240, 240, 240), 2)

        # 关键地标：2号框、斑马线、红绿灯、双锥桶、4号停车区
        z2_x1, _ = to_map(world.zone2_start, 0)
        z2_x2, _ = to_map(world.zone2_end, 0)
        cv2.rectangle(canvas, (z2_x1, 283), (z2_x2, 347), (20, 220, 240), 1)
        zb_x, _ = to_map(world.zebra_start, 0)
        cv2.line(canvas, (zb_x, 285), (zb_x, 345), (255, 255, 255), 3)
        tl_x, _ = to_map(world.traffic_light_s, 0)
        tl_c = (20, 20, 240) if world.traffic_state == "RED" else ((40, 235, 40) if world.traffic_state == "GREEN" else (150, 150, 150))
        cv2.circle(canvas, (tl_x, 275), 6, tl_c, -1)
        for cs, cd in world.cones:
            cx, cy = to_map(cs, cd)
            cv2.circle(canvas, (cx, cy), 4, (235, 120, 30) if world.track_color == "red" else (30, 30, 240), -1)
        pk_x1, _ = to_map(world.parking_start, 0)
        pk_x2, _ = to_map(world.parking_end, 0)
        cv2.rectangle(canvas, (pk_x1, 283), (pk_x2, 347), (20, 220, 240), 2)

        # 小车位置
        car_x, car_y = to_map(world.car.s, world.car.d)
        cv2.circle(canvas, (car_x, car_y), 6, (0, 255, 0), -1)

        # 实时裁判计分板
        s_info = world.referee.summary()
        lines = [
            f"REFEREE | T_run={s_info['t_run']:.1f}s  Penalty=+{s_info['t_penalty']:.0f}s  RedCredit=-{s_info['t_red_credit']:.1f}s",
            f"T_eff={s_info['t_effective']:.1f}s | QR Bonus=+{s_info['qr_bonus']} | ConesHit={s_info['cones_hit']} | ParkOK={s_info['parking_ok']}",
            f"Track={world.track_color}/{world.track_dir:+d} | Light={world.lighting} | OpenSlot={world.open_slot} | DQ={s_info['disqualified']}",
        ]
        for idx, text in enumerate(lines):
            cv2.putText(canvas, text, (662, 385 + idx * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 240), 1, cv2.LINE_AA)
        return canvas
