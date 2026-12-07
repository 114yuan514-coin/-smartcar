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
    GIMBAL_F_PX = 420.0
    GIMBAL_CAM_Z_M = 0.215
    GIMBAL_CAM_X_M = 0.04

    def __init__(self):
        self.last_gimbal_lamps = None
        self.last_gimbal_qr_box = None
        # 预计算 120° 广角轻度桶形畸变 remap 查表（仅在 domain_rand=True 时启用，<0.5ms/帧）
        yy, xx = np.mgrid[0 : self.IMG_H, 0 : self.IMG_W].astype(np.float32)
        cx, cy = self.IMG_W * 0.5, self.IMG_H * 0.5
        nx = (xx - cx) / cx
        ny = (yy - cy) / cy
        r2 = nx * nx + ny * ny
        # k1 = -0.075 模拟真实 120° USB 镜头轻微桶形畸变（外沿略向内收，不破坏核心视场）
        scale = 1.0 + 0.075 * r2
        self._barrel_map_x = (nx * scale * cx + cx).astype(np.float32)
        self._barrel_map_y = (ny * scale * cy + cy).astype(np.float32)

    @staticmethod
    def _integrate_curve_shift(world, s0: float, s1: float) -> float:
        """沿赛道里程 [s0, s1] 分段积分曲率得到平滑横向偏移，彻底消除进出弯瞬跳。"""
        dist = s1 - s0
        if abs(dist) < 1e-4:
            return 0.0
        step = 0.20
        n = max(1, int(math.ceil(abs(dist) / step)))
        ds = dist / n
        heading = 0.0
        lat = 0.0
        s = s0
        for _ in range(n):
            k = world.curvature_at(s + 0.5 * ds)
            lat += (heading + 0.5 * k * ds) * ds
            heading += k * ds
            s += ds
        return lat

    @staticmethod
    def _bump_horizon_shift(world) -> int:
        if not getattr(world, "domain_rand", False):
            return 0
        t = float(getattr(world.referee, "sim_time", 0.0))
        v = abs(float(getattr(world.car, "v", 0.0)))
        amp = min(1.0, 0.35 + v * 0.45)
        return int(round(amp * (6.0 * math.sin(t * 5.3 + world.seed * 0.1) + 3.5 * math.sin(t * 13.7))))

    def _project(self, world, pt_s: float, pt_d: float, horizon_shift: int = 0):
        """将赛道坐标 (pt_s, pt_d) 透视投影到前摄像素 (u, v)，不可见返回 None。"""
        car = world.car
        dx = pt_s - car.s + self.CAM_BACK_OFFSET_M
        if dx <= 0.16 or dx > 7.0:
            return None
        # 分段积分前方弯道曲率引起的道路横向偏移（平滑跨越弯道起止点）
        curve_shift = self._integrate_curve_shift(world, car.s, pt_s)
        dy = (pt_d + curve_shift) - car.d

        cos_p = math.cos(car.psi)
        sin_p = math.sin(car.psi)
        x_cam = dx * cos_p + dy * sin_p
        y_cam = -dx * sin_p + dy * cos_p
        if x_cam <= 0.16:
            return None

        y_hor = self.Y_HORIZON + horizon_shift
        v = y_hor + self.K_Y / x_cam
        if v < y_hor + 2 or v > self.IMG_H + 140:
            return None
        u = (self.IMG_W // 2) + y_cam * (v - y_hor) * self.K_X
        return int(round(u)), int(round(v)), x_cam

    def _project_gimbal_3d(self, world, pt_s: float, pt_d: float, pt_z: float,
                           pitch_deg: float, horizon_shift: int = 0):
        """云台副摄真 3D 针孔透视投影：(pt_s, pt_d, pt_z) -> (u, v, depth_m)。"""
        car = world.car
        dx = pt_s - (car.s + self.GIMBAL_CAM_X_M)
        curve_shift = self._integrate_curve_shift(world, car.s, pt_s)
        dy = (pt_d + curve_shift) - car.d

        cos_p = math.cos(car.psi)
        sin_p = math.sin(car.psi)
        x_c = dx * cos_p + dy * sin_p
        y_c = -dx * sin_p + dy * cos_p
        z_c = pt_z - self.GIMBAL_CAM_Z_M

        pitch = math.radians(pitch_deg)
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        depth = x_c * cp + z_c * sp
        up_cam = -x_c * sp + z_c * cp
        if depth <= 0.12:
            return None

        u = (self.IMG_W * 0.5) + self.GIMBAL_F_PX * (y_c / depth)
        v = (self.IMG_H * 0.5) - self.GIMBAL_F_PX * (up_cam / depth) + horizon_shift
        return int(round(u)), int(round(v)), depth

    def _apply_domain_randomization(self, img, world, is_gimbal: bool = False):
        """
        室外 Sim-to-Real 域随机化退化层（仅在 world.domain_rand=True 时启用）：
          1. 斑驳不规则树影（左/右半道明暗割裂，专门考验左右分侧相对白度循迹）；
          2. 室外色温白平衡漂移；
          3. 轻度 120° 广角桶形畸变；
          4. 车速相关轻微运动模糊。
        """
        if not getattr(world, "domain_rand", False):
            return img
        out = img.astype(np.float32)
        h, w = out.shape[:2]

        # 1. 地面斑驳树影（随里程 s 移动的斜向暗影带，亮度降至 0.52x，考验抗半阴半阳！）
        if not is_gimbal:
            phase = int(round((world.car.s * 38.0 + world.seed * 7) % w))
            y_start = max(0, min(h - 1, self.Y_HORIZON - 8))
            yy, xx = np.mgrid[y_start:h, 0:w]
            # 斜向斑驳阴影：覆盖赛道左半或右半的一段不规则带状树影
            wave = np.sin((xx + 0.55 * yy + phase) * 0.017) + 0.45 * np.cos((xx * 0.029 - yy * 0.021))
            shadow_mask = wave > 0.52
            out[y_start:h, :][shadow_mask] *= 0.54

        # 2. 白平衡色温漂移（基于 seed 固定整场偏移，±7%）
        seed_f = float(getattr(world, "seed", 2026))
        g_b = 1.0 + 0.06 * math.sin(seed_f * 1.13)
        g_g = 1.0 + 0.03 * math.cos(seed_f * 0.77)
        g_r = 1.0 - 0.05 * math.sin(seed_f * 1.13)
        out[:, :, 0] *= g_b
        out[:, :, 1] *= g_g
        out[:, :, 2] *= g_r

        res = np.clip(out, 0, 255).astype(np.uint8)

        # 3. 轻度 120° 桶形畸变（仅前摄广角）
        if not is_gimbal:
            res = cv2.remap(res, self._barrel_map_x, self._barrel_map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 4. 高速轻微运动模糊
        if abs(getattr(world.car, "v", 0.0)) > 1.35:
            res = cv2.GaussianBlur(res, (3, 3), 0.6)
        return res

    def _apply_lighting(self, img, lighting: str, is_gimbal: bool = False):
        """模拟正午晴天 / 阴天树荫 / 斜逆光强反光三种室外光照环境。"""
        if lighting == "cloudy":
            out = (img.astype(np.float32) * 0.80).clip(0, 255).astype(np.uint8)
            return out
        if lighting == "glare":
            out = img.astype(np.float32)
            if is_gimbal:
                # 仰角云台画面模拟正午逆光整幅大气眩光泛白（绝不把路面矩形反光块贴到半空灯箱上！）
                out = np.clip(out * 1.06 + 14.0, 0, 255)
            else:
                # 模拟正午斜逆光路面镜面泛白（只加在地面，考验 config_glare.json 高阈值！）
                out[245:315, 180:460] = np.clip(out[245:315, 180:460] + 45.0, 0, 255)
            return out.astype(np.uint8)
        return img

    def render_front(self, world) -> np.ndarray:
        """渲染前视摄像头 640x480 BGR 画面（含白线/隔壁道/蓝挡板/斑马线/反色锥桶/黄胶带停车区）。"""
        frame = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)
        h_shift = self._bump_horizon_shift(world)
        y_hor = max(180, min(250, self.Y_HORIZON + h_shift))

        # 1. 天空与跑道底色
        frame[0:y_hor, :] = (210, 200, 190)
        frame[0:55, :] = (232, 182, 122)  # 顶部蓝天（考验蓝挡板 ROI 不切到最顶）
        if world.track_color == "red":
            track_bgr = (55, 65, 165)     # 砖红塑胶跑道
            cone_bgr = (220, 90, 20)      # 反色：蓝色 8cm 锥桶
        else:
            track_bgr = (195, 115, 35)    # 蓝色塑胶跑道
            cone_bgr = (20, 30, 230)      # 反色：红色 8cm 锥桶
        frame[y_hor : self.IMG_H, :] = track_bgr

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
                proj = self._project(world, ps, lat_d, horizon_shift=h_shift)
                if proj is not None:
                    pts.append((proj[0], proj[1]))
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], (246, 246, 246), thickness)

        # 3. 2 号程序切换区黄框（s = 5.0 ~ 6.6m）
        if car.s < world.zone2_end + 0.5:
            for ps in (world.zone2_start, world.zone2_end):
                p1 = self._project(world, ps, -world.lane_half_width, horizon_shift=h_shift)
                p2 = self._project(world, ps, +world.lane_half_width, horizon_shift=h_shift)
                if p1 and p2:
                    cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (20, 225, 240), 10)

        # 4. 斑马线（7 条纵向 A4 白纸条纹，还原真实赛场第一视角）
        if world.zebra_start - 4.5 <= car.s <= world.zebra_end + 0.2:
            stripe_centers = [-0.48, -0.32, -0.16, 0.00, +0.16, +0.32, +0.48]
            half_sw = 0.040
            for sc in stripe_centers:
                p_fl = self._project(world, world.zebra_start, sc - half_sw, horizon_shift=h_shift)
                p_fr = self._project(world, world.zebra_start, sc + half_sw, horizon_shift=h_shift)
                p_bl = self._project(world, world.zebra_end, sc - half_sw, horizon_shift=h_shift)
                p_br = self._project(world, world.zebra_end, sc + half_sw, horizon_shift=h_shift)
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
            proj = self._project(world, item["s"], item["d"], horizon_shift=h_shift)
            if proj is not None:
                dist_draw.append((proj[2], proj[0], proj[1], item))
        for x_cam, u, v_bot, item in sorted(dist_draw, reverse=True):
            if not (-60 <= u <= self.IMG_W + 60 and 210 <= v_bot <= 475):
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
            proj = self._project(world, cs, cd, horizon_shift=h_shift)
            if proj is not None:
                cone_draw.append((proj[2], proj[0], proj[1]))
        for x_cam, u, v_bot in sorted(cone_draw, reverse=True):
            if 215 <= v_bot <= 465:
                h_px = max(20, min(58, int(36.0 / max(x_cam, 0.35))))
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
            p_el1 = self._project(world, world.parking_start, -world.lane_half_width, horizon_shift=h_shift)
            p_er1 = self._project(world, world.parking_start, +world.lane_half_width, horizon_shift=h_shift)
            p_el2 = self._project(world, world.parking_start + 0.16, -world.lane_half_width, horizon_shift=h_shift)
            p_er2 = self._project(world, world.parking_start + 0.16, +world.lane_half_width, horizon_shift=h_shift)
            if p_el1 and p_er1 and p_el2 and p_er2:
                poly = np.array([
                    [p_el1[0], p_el1[1]],
                    [p_er1[0], p_er1[1]],
                    [p_er2[0], p_er2[1]],
                    [p_el2[0], p_el2[1]],
                ], dtype=np.int32)
                cv2.fillPoly(frame, [poly], (20, 225, 240))

            # 中间分隔竖向黄胶带
            p_m1 = self._project(world, world.parking_start, 0.0, horizon_shift=h_shift)
            p_m2 = self._project(world, world.parking_end, 0.0, horizon_shift=h_shift)
            if p_m1 and p_m2:
                cv2.line(frame, (p_m1[0], p_m1[1]), (p_m2[0], p_m2[1]), (20, 225, 240), 10)

            # 停车区一侧的 40x50cm 实拍同款折叠大蓝挡板（直立面 + 贴地蓝底舌）
            if world.blocked_slot == "LEFT":
                b_l, b_r = -0.54, -0.06
            else:
                b_l, b_r = +0.06, +0.54
            pb_fl = self._project(world, world.parking_start + 0.08, b_l, horizon_shift=h_shift)
            pb_fr = self._project(world, world.parking_start + 0.08, b_r, horizon_shift=h_shift)
            pb_l = self._project(world, world.parking_start + 0.35, b_l, horizon_shift=h_shift)
            pb_r = self._project(world, world.parking_start + 0.35, b_r, horizon_shift=h_shift)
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

        out = self._apply_lighting(frame, world.lighting)
        return self._apply_domain_randomization(out, world, is_gimbal=False)

    def render_gimbal(self, world, pitch_deg: float, stage: str) -> np.ndarray:
        """
        真 3D 透视投影云台副摄像头 640x480 BGR 画面（受 car.s / car.d / car.psi / pitch_deg 真实驱动！）：
          - 抬头 (pitch >= 15°)：透视投影横排三灯铝型材龙门架 (z=0.90m, 间距 21.8cm, 半径 6.8cm)；
          - 低头 (pitch <= -15°)：透视投影 4 号停车区对应空位前方的收款二维码立牌。
        """
        frame = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)
        h_shift = self._bump_horizon_shift(world)
        # 地平线随云台俯仰真实上下移动：pitch>0 抬头时地平线下移，pitch<0 低头时地平线上移
        y_hor = int(round(self.IMG_H * 0.5 + self.GIMBAL_F_PX * math.tan(math.radians(pitch_deg)) + h_shift))
        y_hor_c = max(0, min(self.IMG_H, y_hor))
        frame[0:y_hor_c, :] = (210, 200, 190)
        frame[y_hor_c : self.IMG_H, :] = (55, 65, 165) if world.track_color == "red" else (195, 115, 35)

        self.last_gimbal_lamps = None
        self.last_gimbal_qr_box = None

        # 干扰项：左右两侧绿树叶与赛事红横幅（foliage_banners/chaos 组下加重，检验三圆几何定位抗干扰！）
        cv2.circle(frame, (55, 70), 10, (40, 165, 40), -1)
        if getattr(world, "distractor_group", "none") in ("foliage_banners", "chaos"):
            cv2.circle(frame, (80, 95), 42, (38, 195, 42), -1)
            cv2.circle(frame, (565, 85), 45, (35, 200, 45), -1)
            cv2.rectangle(frame, (15, 130), (145, 185), (20, 25, 235), -1)
            cv2.rectangle(frame, (505, 125), (625, 180), (20, 25, 235), -1)

        # 1. 真 3D 透视投影横排三灯铝型材龙门架 (左红 d=-0.218m | 中黄 d=0 | 右绿 d=+0.218m, z=0.90m)
        dist_tl = world.traffic_light_s - world.car.s
        if 0.20 <= dist_tl <= 4.8:
            z_lamp = 0.90
            lamp_d_off = 0.218
            lamp_r_m = 0.068
            p_r = self._project_gimbal_3d(world, world.traffic_light_s, -lamp_d_off, z_lamp, pitch_deg, h_shift)
            p_y = self._project_gimbal_3d(world, world.traffic_light_s, 0.0, z_lamp, pitch_deg, h_shift)
            p_g = self._project_gimbal_3d(world, world.traffic_light_s, +lamp_d_off, z_lamp, pitch_deg, h_shift)
            p_bar_l = self._project_gimbal_3d(world, world.traffic_light_s, -0.58, z_lamp - 0.11, pitch_deg, h_shift)
            p_bar_r = self._project_gimbal_3d(world, world.traffic_light_s, +0.58, z_lamp - 0.11, pitch_deg, h_shift)
            p_leg_l = self._project_gimbal_3d(world, world.traffic_light_s, -0.58, 0.0, pitch_deg, h_shift)
            p_leg_r = self._project_gimbal_3d(world, world.traffic_light_s, +0.58, 0.0, pitch_deg, h_shift)

            if p_r and p_y and p_g:
                r_lamp = max(5, min(60, int(round(self.GIMBAL_F_PX * lamp_r_m / max(0.25, p_y[2])))))
                # 仅当灯箱大致落入画面内时绘制
                if -r_lamp <= p_y[1] <= self.IMG_H + r_lamp and -120 <= p_y[0] <= self.IMG_W + 120:
                    centers = [(p_r[0], p_r[1]), (p_y[0], p_y[1]), (p_g[0], p_g[1])]
                    self.last_gimbal_lamps = (centers, r_lamp)

                    # 铝型材龙门架横梁与双立柱 + 右侧黑红电池盒
                    bar_t = max(4, r_lamp // 2)
                    if p_bar_l and p_bar_r:
                        cv2.line(frame, (p_bar_l[0], p_bar_l[1]), (p_bar_r[0], p_bar_r[1]), (205, 210, 215), bar_t)
                        if p_leg_l:
                            cv2.line(frame, (p_bar_l[0], p_bar_l[1]), (p_leg_l[0], p_leg_l[1]), (190, 195, 200), bar_t)
                        if p_leg_r:
                            cv2.line(frame, (p_bar_r[0], p_bar_r[1]), (p_leg_r[0], p_leg_r[1]), (190, 195, 200), bar_t)

                    # 3:1 炭黑三灯横排灯箱（随透视真实缩放偏移）
                    pad_x = int(round(r_lamp * 1.60))
                    pad_y = int(round(r_lamp * 1.55))
                    bx1 = min(p_r[0], p_g[0]) - pad_x
                    bx2 = max(p_r[0], p_g[0]) + pad_x
                    by1 = min(p_r[1], p_y[1], p_g[1]) - pad_y
                    by2 = max(p_r[1], p_y[1], p_g[1]) + pad_y
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (28, 30, 32), -1)
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (135, 140, 145), 2)

                    # 电池盒紧贴灯箱右侧
                    bat_w = max(10, int(round(r_lamp * 1.1)))
                    bat_h = max(6, int(round(r_lamp * 0.5)))
                    cv2.rectangle(frame, (bx2 + 4, by2 - bat_h), (bx2 + 4 + bat_w, by2), (32, 32, 36), -1)
                    cv2.rectangle(frame, (bx2 + 4 + bat_w // 3, by2 - bat_h), (bx2 + 4 + (2 * bat_w) // 3, by2), (35, 35, 210), -1)

                    def _draw_led_matrix(cx, cy, r_px, bead_col):
                        bead_r = max(1, int(round(r_px * 0.08)))
                        cv2.circle(frame, (cx, cy), bead_r, bead_col, -1)
                        for ring_frac, count in ((0.36, 6), (0.68, 12)):
                            ring_r = r_px * ring_frac
                            for k in range(count):
                                ang = (2.0 * math.pi * k) / count
                                bx = int(round(cx + ring_r * math.cos(ang)))
                                by = int(round(cy + ring_r * math.sin(ang)))
                                cv2.circle(frame, (bx, by), bead_r, bead_col, -1)

                    red_on = (world.traffic_state == "RED")
                    grn_on = (world.traffic_state == "GREEN")
                    washed_g = bool(getattr(world, "glare_washed_green", False))

                    # 左红灯
                    cv2.circle(frame, centers[0], r_lamp, (24, 24, 225) if red_on else (28, 28, 155), -1)
                    if red_on:
                        _draw_led_matrix(centers[0][0], centers[0][1], r_lamp, (188, 188, 255))

                    # 中黄灯（琥珀塑料罩，常灭）
                    cv2.circle(frame, centers[1], r_lamp, (22, 142, 205), -1)

                    # 右绿灯（支持正午强光晒白泛白绿灯故障注入）
                    if grn_on:
                        if washed_g:
                            cv2.circle(frame, centers[2], r_lamp, (195, 245, 200), -1)
                            _draw_led_matrix(centers[2][0], centers[2][1], r_lamp, (222, 255, 226))
                        else:
                            cv2.circle(frame, centers[2], r_lamp, (30, 155, 34), -1)
                            _draw_led_matrix(centers[2][0], centers[2][1], r_lamp, (190, 255, 198))
                    else:
                        cv2.circle(frame, centers[2], r_lamp, (26, 112, 28), -1)

                    for cx, cy in centers:
                        cv2.circle(frame, (cx, cy), r_lamp + 2, (16, 18, 20), max(2, r_lamp // 10))

        # 2. 真 3D 透视投影 4 号停车区收款二维码（立于开放车位前方地面，随停车位置与云台下俯角真实成像）
        if world.car.s >= world.parking_start - 0.5 and pitch_deg <= -12.0:
            qr_s = world.parking_start + 1.48
            qr_d = +0.30 if world.open_slot == "RIGHT" else -0.30
            p_qr = self._project_gimbal_3d(world, qr_s, qr_d, 0.03, pitch_deg, h_shift)
            if p_qr is not None:
                qu, qv, qdepth = p_qr
                half_px = max(32, min(140, int(round(self.GIMBAL_F_PX * 0.115 / max(0.20, qdepth)))))
                qx1, qy1 = qu - half_px, qv - half_px
                qx2, qy2 = qu + half_px, qv + half_px
                if qx2 > 20 and qx1 < self.IMG_W - 20 and qy2 > 20 and qy1 < self.IMG_H - 20:
                    self.last_gimbal_qr_box = (qx1, qy1, qx2, qy2)
                    cv2.rectangle(frame, (qx1, qy1), (qx2, qy2), (245, 245, 245), -1)
                    sz = qx2 - qx1
                    pad = max(4, int(round(sz * 0.075)))
                    find_sz = max(12, int(round(sz * 0.20)))
                    for ox, oy in [
                        (qx1 + pad, qy1 + pad),
                        (qx2 - pad - find_sz, qy1 + pad),
                        (qx1 + pad, qy2 - pad - find_sz),
                    ]:
                        cv2.rectangle(frame, (ox, oy), (ox + find_sz, oy + find_sz), (15, 15, 15), -1)
                        in1 = max(2, find_sz // 6)
                        in2 = max(4, find_sz // 3)
                        cv2.rectangle(frame, (ox + in1, oy + in1), (ox + find_sz - in1, oy + find_sz - in1), (245, 245, 245), -1)
                        cv2.rectangle(frame, (ox + in2, oy + in2), (ox + find_sz - in2, oy + find_sz - in2), (15, 15, 15), -1)
                    cell = max(4, sz // 14)
                    for gx in range(qx1 + int(sz * 0.34), qx2 - int(sz * 0.14), cell):
                        for gy in range(qy1 + int(sz * 0.34), qy2 - int(sz * 0.14), cell):
                            if ((gx // cell) + (gy // cell)) % 2 == 0:
                                cv2.rectangle(frame, (gx, gy), (gx + cell - 2, gy + cell - 2), (15, 15, 15), -1)
                    cv2.putText(frame, "QR 0.01 RMB OK", (max(6, qx1 + 8), min(self.IMG_H - 10, qy2 + 22)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 0), 2)

        out = self._apply_lighting(frame, world.lighting, is_gimbal=True)
        return self._apply_domain_randomization(out, world, is_gimbal=True)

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
            lamp_circles=self.last_gimbal_lamps,
            qr_box=self.last_gimbal_qr_box,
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
