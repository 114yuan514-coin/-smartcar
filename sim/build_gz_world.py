#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2026 第二十一届全国大学生智能汽车竞赛（室外 5G 远程驾驶无人车赛）
官方 1:1 标准田径场 1-2-3-4 赛道 SDF 1.9 生成器 (sim/build_gz_world.py)

严格对齐《比赛规则.pdf》图 1 及第 2.2 节全部尺寸：
  - 400m 标准田径跑道弯道 + 主直道（1 号发车区 -> 圆弧弯道 -> 2 号切换区 -> 3 号斑马线 -> 1.0m 光电红绿灯 -> 2 个 8cm 反色锥桶 -> 4 号双格黄框停车区）
  - 含隔壁跑道白边线 + 室外暗绿操场草坪 + 毫米级塑胶微接缝
  - 红绿灯采用 60x17x6.7cm 炭黑龙门架（离地 40cm）+ 独立可切亮灭 3D 自发光 LED（由 gz_referee.py 在 1.0m 光电线真实触发红->绿切换）
  - 支持 --blocked-slot LEFT|RIGHT 随机切换 4 号区遮挡挡板，--track-color red|blue 切换红/蓝塑胶跑道

用法：
  python3 sim/build_gz_world.py --blocked-slot LEFT --track-color red
"""

import argparse
import math
import os
import random


SUN_PROFILES = {
    "sunny": {
        "ambient": "0.55 0.55 0.55 1",
        "bg": "0.48 0.68 0.92 1",
        "diffuse": "0.94 0.92 0.88 1",
        "specular": "0.32 0.32 0.32 1",
        "direction": "-0.30 0.18 -0.92",
    },
    "glare": {
        "ambient": "0.66 0.65 0.62 1",
        "bg": "0.68 0.80 0.96 1",
        "diffuse": "1.00 0.97 0.90 1",
        "specular": "0.55 0.55 0.52 1",
        "direction": "-0.55 0.12 -0.82",
    },
    "cloudy": {
        "ambient": "0.46 0.48 0.52 1",
        "bg": "0.56 0.60 0.66 1",
        "diffuse": "0.62 0.64 0.68 1",
        "specular": "0.10 0.10 0.10 1",
        "direction": "-0.15 0.10 -0.98",
    },
    "sunset": {
        "ambient": "0.48 0.40 0.34 1",
        "bg": "0.82 0.56 0.40 1",
        "diffuse": "0.95 0.72 0.52 1",
        "specular": "0.38 0.28 0.20 1",
        "direction": "-0.65 0.35 -0.66",
    },
}


def build_sdf(blocked_slot: str = "LEFT", track_color: str = "red",
              sun_mode: str = "sunny", cone_jitter: float = 0.0, seed: int = 2026) -> str:
    blocked_slot = blocked_slot.upper()
    is_red = (track_color.lower() == "red")
    sun = SUN_PROFILES.get(str(sun_mode).lower(), SUN_PROFILES["sunny"])
    rng = random.Random(int(seed))
    cj = max(0.0, min(0.08, float(cone_jitter)))
    c1_x = 24.5 + (rng.uniform(-cj, cj) if cj > 0 else 0.0)
    c1_y = 0.22 + (rng.uniform(-cj * 0.5, cj * 0.5) if cj > 0 else 0.0)
    c2_x = 26.7 + (rng.uniform(-cj, cj) if cj > 0 else 0.0)
    c2_y = -0.22 + (rng.uniform(-cj * 0.5, cj * 0.5) if cj > 0 else 0.0)

    # 跑道与反色锥桶 PBR 材质
    if is_red:
        trk_amb, trk_dif = "0.52 0.20 0.16 1", "0.66 0.24 0.19 1"
        cone_amb, cone_dif = "0.04 0.24 0.88 1", "0.06 0.36 0.98 1"
    else:
        trk_amb, trk_dif = "0.14 0.28 0.58 1", "0.18 0.36 0.72 1"
        cone_amb, cone_dif = "0.82 0.12 0.08 1", "0.95 0.16 0.10 1"

    # 4 号停车区蓝挡板位置（ROS +Y 为左，-Y 为右）
    park_board_y = 0.305 if blocked_slot == "LEFT" else -0.305

    # 生成 1 号发车区 -> 2 号切换区 的标准田径场圆弧弯道（30 段平滑拼接，半径 R=12m，逆时针接入 x=4.0, y=0）
    curve_xml = []
    R = 12.0
    cx, cy = 4.0, -R  # 圆心在 (4.0, -12.0)，theta=pi/2 处正好切于 (4.0, 0.0) 朝向 +X！
    n_seg = 24
    arc_total = math.radians(105.0)
    d_th = arc_total / n_seg
    seg_len = R * d_th * 1.04
    for i in range(n_seg):
        th = math.pi * 0.5 + (i + 0.5) * d_th
        px = cx + R * math.cos(th)
        py = cy + R * math.sin(th)
        yaw = th - math.pi * 0.5  # 沿逆时针切线方向
        # 3 条并排标准田径跑道宽 (3.66m) + 4 条白分界线
        curve_xml.append(
            f"""        <visual name="curve_trk_{i}">
          <pose>{px:.3f} {py:.3f} -0.002 0 0 {yaw:.4f}</pose>
          <geometry><box><size>{seg_len:.3f} 3.66 0.004</size></box></geometry>
          <material><ambient>{trk_amb}</ambient><diffuse>{trk_dif}</diffuse></material>
        </visual>"""
        )
        for li, lat in enumerate((-1.83, -0.61, 0.61, 1.83)):
            lx = px - lat * math.sin(yaw)
            ly = py + lat * math.cos(yaw)
            curve_xml.append(
                f"""        <visual name="curve_wl_{i}_{li}">
          <pose>{lx:.3f} {ly:.3f} 0.001 0 0 {yaw:.4f}</pose>
          <geometry><box><size>{seg_len:.3f} 0.05 0.002</size></box></geometry>
          <material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.98 0.98 0.98 1</diffuse></material>
        </visual>"""
            )

    # 1 号发车区黄胶带框（位于弯道起点处）
    th_z1 = math.pi * 0.5 + arc_total * 0.85
    z1x = cx + R * math.cos(th_z1)
    z1y = cy + R * math.sin(th_z1)
    z1yaw = th_z1 - math.pi * 0.5

    curve_block = "\n".join(curve_xml)

    return f"""<?xml version="1.0"?>
<!--
  2026 第二十一届全国大学生智能汽车竞赛 · 室外 5G 远程驾驶无人车赛 1:1 官方标准赛道 (SDF 1.9)
  由 sim/build_gz_world.py 自动生成 | track_color={track_color} | blocked_slot={blocked_slot}
-->
<sdf version="1.9">
  <world name="smartcar_track_2026">
    <physics name="2ms" type="ignored">
      <max_step_size>0.002</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>

    <scene>
      <ambient>{sun["ambient"]}</ambient>
      <background>{sun["bg"]}</background>
      <shadows>true</shadows>
    </scene>

    <light type="directional" name="outdoor_sun">
      <cast_shadows>true</cast_shadows>
      <pose>15 0 20 0 0 0</pose>
      <diffuse>{sun["diffuse"]}</diffuse>
      <specular>{sun["specular"]}</specular>
      <direction>{sun["direction"]}</direction>
    </light>

    <!-- 400m 标准田径场：室外暗绿草坪 + 1号弯道 + 主直道(3条并排跑道，中道为本赛道 y∈[-0.61,+0.61]) -->
    <model name="official_athletics_track">
      <static>true</static>
      <link name="ground_link">
        <collision name="ground_col"><geometry><plane><normal>0 0 1</normal><size>100 60</size></plane></geometry></collision>
        <visual name="stadium_grass">
          <pose>16.0 -6.0 -0.006 0 0 0</pose>
          <geometry><box><size>80.0 50.0 0.004</size></box></geometry>
          <material><ambient>0.11 0.25 0.11 1</ambient><diffuse>0.15 0.34 0.14 1</diffuse></material>
        </visual>

        <!-- 主直道 3 条标准田径道 (x=4.0~40.0m, 总宽 3.66m) -->
        <visual name="straight_track">
          <pose>22.0 0 -0.002 0 0 0</pose>
          <geometry><box><size>36.0 3.66 0.004</size></box></geometry>
          <material><ambient>{trk_amb}</ambient><diffuse>{trk_dif}</diffuse><specular>0.18 0.18 0.18 1</specular></material>
        </visual>
        <!-- 本道左右白线 (±0.61m) 与隔壁道白线 (±1.83m) -->
        <visual name="wl_outer_l"><pose>22.0  1.83 0.001 0 0 0</pose><geometry><box><size>36.0 0.05 0.002</size></box></geometry><material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.98 0.98 0.98 1</diffuse></material></visual>
        <visual name="wl_main_l" ><pose>22.0  0.61 0.001 0 0 0</pose><geometry><box><size>36.0 0.05 0.002</size></box></geometry><material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.98 0.98 0.98 1</diffuse></material></visual>
        <visual name="wl_main_r" ><pose>22.0 -0.61 0.001 0 0 0</pose><geometry><box><size>36.0 0.05 0.002</size></box></geometry><material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.98 0.98 0.98 1</diffuse></material></visual>
        <visual name="wl_outer_r"><pose>22.0 -1.83 0.001 0 0 0</pose><geometry><box><size>36.0 0.05 0.002</size></box></geometry><material><ambient>0.95 0.95 0.95 1</ambient><diffuse>0.98 0.98 0.98 1</diffuse></material></visual>

        <!-- 1 号发车区 -> 2 号切换区 标准田径场圆弧弯道 -->
{curve_block}

        <!-- 1 号发车区黄框 (规则 2.2.1: 10cm 宽黄胶带, 1.83m x 1.22m) -->
        <visual name="zone1_yellow">
          <pose>{z1x:.3f} {z1y:.3f} 0.0015 0 0 {z1yaw:.4f}</pose>
          <geometry><box><size>0.10 1.22 0.002</size></box></geometry>
          <material><ambient>0.90 0.80 0.05 1</ambient><diffuse>0.98 0.88 0.06 1</diffuse></material>
        </visual>

        <!-- 2 号程序切换区黄胶带框 (x=5.0~6.83m, 10cm 宽黄胶带) -->
        <visual name="zone2_entry"><pose>5.00 0 0.0015 0 0 0</pose><geometry><box><size>0.10 1.22 0.002</size></box></geometry><material><ambient>0.90 0.80 0.05 1</ambient><diffuse>0.98 0.88 0.06 1</diffuse></material></visual>
        <visual name="zone2_exit" ><pose>6.83 0 0.0015 0 0 0</pose><geometry><box><size>0.10 1.22 0.002</size></box></geometry><material><ambient>0.90 0.80 0.05 1</ambient><diffuse>0.98 0.88 0.06 1</diffuse></material></visual>

        <!-- 毫米级塑胶跑道微接缝（检验真实颠簸防抖） -->
        <collision name="seam_1"><pose>13.8 0 0.0015 0 0 0</pose><geometry><box><size>0.06 1.22 0.003</size></box></geometry></collision>
        <collision name="seam_2"><pose>29.5 0 0.0015 0 0 0</pose><geometry><box><size>0.06 1.22 0.003</size></box></geometry></collision>
      </link>
    </model>

    <!-- 2 号区发车蓝挡板 (规则 2.2.1(3): 长 40cm 高 50cm，位于车头前 15cm 处 x=6.15m) -->
    <model name="launch_blue_board">
      <static>true</static>
      <pose>6.15 0 0.25 0 0 0</pose>
      <link name="board_link">
        <visual name="vis">
          <geometry><box><size>0.03 0.40 0.50</size></box></geometry>
          <material><ambient>0.04 0.24 0.88 1</ambient><diffuse>0.06 0.36 0.98 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 3 号斑马线 (规则 2.2.3: 10.5cm x 29.7cm A4 白条，空隙 10.5cm，居中 5 条) -->
    <model name="zebra_crossing">
      <static>true</static>
      <pose>15.15 0 0.0018 0 0 0</pose>
      <link name="zebra_link">
        <visual name="s1"><pose>0 -0.42 0 0 0 0</pose><geometry><box><size>0.297 0.105 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>1 1 1 1</diffuse></material></visual>
        <visual name="s2"><pose>0 -0.21 0 0 0 0</pose><geometry><box><size>0.297 0.105 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>1 1 1 1</diffuse></material></visual>
        <visual name="s3"><pose>0  0.00 0 0 0 0</pose><geometry><box><size>0.297 0.105 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>1 1 1 1</diffuse></material></visual>
        <visual name="s4"><pose>0  0.21 0 0 0 0</pose><geometry><box><size>0.297 0.105 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>1 1 1 1</diffuse></material></visual>
        <visual name="s5"><pose>0  0.42 0 0 0 0</pose><geometry><box><size>0.297 0.105 0.002</size></box></geometry><material><ambient>0.96 0.96 0.96 1</ambient><diffuse>1 1 1 1</diffuse></material></visual>
      </link>
    </model>

    <!-- 1.0m 光电红绿灯龙门架 (规则 2.2.5: 60x17x6.7cm 炭黑灯箱，底部离地 40cm，x=20.6m) -->
    <model name="traffic_light_gantry">
      <static>true</static>
      <pose>20.6 0 0 0 0 0</pose>
      <link name="gantry_link">
        <!-- 两侧支架立柱（位于白线外侧 ±0.72m） -->
        <visual name="leg_l"><pose>0  0.72 0.25 0 0 0</pose><geometry><box><size>0.04 0.04 0.50</size></box></geometry><material><diffuse>0.25 0.25 0.28 1</diffuse></material></visual>
        <visual name="leg_r"><pose>0 -0.72 0.25 0 0 0</pose><geometry><box><size>0.04 0.04 0.50</size></box></geometry><material><diffuse>0.25 0.25 0.28 1</diffuse></material></visual>
        <visual name="bar"  ><pose>0  0.00 0.485 0 0 0</pose><geometry><box><size>0.04 1.48 0.04</size></box></geometry><material><diffuse>0.25 0.25 0.28 1</diffuse></material></visual>
        <!-- 炭黑灯箱本体 (底 z=0.40, 中心 z=0.485, 高 0.17) -->
        <visual name="housing">
          <pose>0 0 0.485 0 0 0</pose>
          <geometry><box><size>0.067 0.60 0.17</size></box></geometry>
          <material><ambient>0.03 0.03 0.03 1</ambient><diffuse>0.05 0.05 0.05 1</diffuse></material>
        </visual>
        <!-- 常暗底罩（红/黄/绿三圆罩，保证任何时刻都能稳定检出横排三圆 d/r 几何！） -->
        <visual name="lens_red_off">
          <pose>-0.035  0.19 0.485 0 1.5708 0</pose>
          <geometry><cylinder><radius>0.056</radius><length>0.006</length></cylinder></geometry>
          <material><ambient>0.14 0.02 0.02 1</ambient><diffuse>0.20 0.03 0.03 1</diffuse></material>
        </visual>
        <visual name="lens_yel_off">
          <pose>-0.035  0.00 0.485 0 1.5708 0</pose>
          <geometry><cylinder><radius>0.056</radius><length>0.006</length></cylinder></geometry>
          <material><ambient>0.16 0.13 0.02 1</ambient><diffuse>0.22 0.18 0.03 1</diffuse></material>
        </visual>
        <visual name="lens_grn_off">
          <pose>-0.035 -0.19 0.485 0 1.5708 0</pose>
          <geometry><cylinder><radius>0.056</radius><length>0.006</length></cylinder></geometry>
          <material><ambient>0.01 0.10 0.02 1</ambient><diffuse>0.02 0.16 0.04 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 独立自发光 LED 芯（初始全灭藏于灯箱内 x=20.595；车压 1.0m 光电线后由 gz_referee 亮红灯 -> 4s 后切绿灯！） -->
    <model name="tl_red_led">
      <static>true</static>
      <pose>20.595 0.19 0.485 0 1.5708 0</pose>
      <link name="led_link">
        <visual name="core"><geometry><cylinder><radius>0.044</radius><length>0.006</length></cylinder></geometry>
          <material><ambient>1 0.15 0.15 1</ambient><diffuse>1 0.2 0.2 1</diffuse><emissive>1.0 0.15 0.15 1</emissive></material>
        </visual>
        <visual name="hotspot"><pose>0 0 -0.002 0 0 0</pose><geometry><cylinder><radius>0.020</radius><length>0.006</length></cylinder></geometry>
          <material><emissive>1.0 0.85 0.85 1</emissive></material>
        </visual>
      </link>
    </model>
    <model name="tl_green_led">
      <static>true</static>
      <!-- 初始藏在灯箱内部 x=20.595，切绿灯时移出到 x=20.558 -->
      <pose>20.595 -0.19 0.485 0 1.5708 0</pose>
      <link name="led_link">
        <visual name="core"><geometry><cylinder><radius>0.044</radius><length>0.006</length></cylinder></geometry>
          <material><ambient>0.15 1 0.25 1</ambient><diffuse>0.2 1 0.3 1</diffuse><emissive>0.15 1.0 0.25 1</emissive></material>
        </visual>
        <visual name="hotspot"><pose>0 0 -0.002 0 0 0</pose><geometry><cylinder><radius>0.020</radius><length>0.006</length></cylinder></geometry>
          <material><emissive>0.85 1.0 0.85 1</emissive></material>
        </visual>
      </link>
    </model>

    <!-- 可物理撞飞的 8cm 高、7.8cm 底径反色双锥桶（规则 2.2.4: 间距 <=3m，支持变量环境随机抖动） -->
    <model name="cone_1">
      <pose>{c1_x:.3f} {c1_y:.3f} 0.04 0 0 0</pose>
      <link name="cone_link">
        <inertial><mass>0.04</mass><inertia><ixx>0.00003</ixx><iyy>0.00003</iyy><izz>0.00003</izz></inertia></inertial>
        <collision name="col"><geometry><cylinder><radius>0.039</radius><length>0.08</length></cylinder></geometry></collision>
        <visual name="vis"><geometry><cylinder><radius>0.039</radius><length>0.08</length></cylinder></geometry>
          <material><ambient>{cone_amb}</ambient><diffuse>{cone_dif}</diffuse></material>
        </visual>
      </link>
    </model>
    <model name="cone_2">
      <pose>{c2_x:.3f} {c2_y:.3f} 0.04 0 0 0</pose>
      <link name="cone_link">
        <inertial><mass>0.04</mass><inertia><ixx>0.00003</ixx><iyy>0.00003</iyy><izz>0.00003</izz></inertia></inertial>
        <collision name="col"><geometry><cylinder><radius>0.039</radius><length>0.08</length></cylinder></geometry></collision>
        <visual name="vis"><geometry><cylinder><radius>0.039</radius><length>0.08</length></cylinder></geometry>
          <material><ambient>{cone_amb}</ambient><diffuse>{cone_dif}</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 4 号黄胶带停车区 (规则 2.2.1(4): 1.83m x 1.22m, 10cm 宽黄胶带 + 中线分格 + 50x40cm 蓝挡板) -->
    <model name="parking_zone_4">
      <static>true</static>
      <pose>30.5 0 0.0018 0 0 0</pose>
      <link name="park_link">
        <visual name="entry_tape" ><pose>0.00  0.00 0 0 0 0</pose><geometry><box><size>0.10 1.22 0.002</size></box></geometry><material><ambient>0.92 0.82 0.04 1</ambient><diffuse>1.0 0.90 0.05 1</diffuse></material></visual>
        <visual name="center_tape"><pose>0.915 0.00 0 0 0 0</pose><geometry><box><size>1.83 0.10 0.002</size></box></geometry><material><ambient>0.92 0.82 0.04 1</ambient><diffuse>1.0 0.90 0.05 1</diffuse></material></visual>
        <visual name="end_tape"   ><pose>1.83  0.00 0 0 0 0</pose><geometry><box><size>0.10 1.22 0.002</size></box></geometry><material><ambient>0.92 0.82 0.04 1</ambient><diffuse>1.0 0.90 0.05 1</diffuse></material></visual>
        <!-- 左右车位底端二维码立牌 (10cm x 10cm) -->
        <visual name="qr_left" ><pose>1.72  0.30 0.08 0 0.35 0</pose><geometry><box><size>0.01 0.14 0.14</size></box></geometry><material><diffuse>0.96 0.96 0.96 1</diffuse></material></visual>
        <visual name="qr_right"><pose>1.72 -0.30 0.08 0 0.35 0</pose><geometry><box><size>0.01 0.14 0.14</size></box></geometry><material><diffuse>0.96 0.96 0.96 1</diffuse></material></visual>
      </link>
    </model>

    <!-- 独立可移动的 4 号区遮挡蓝挡板（支持 ~/gz 菜单按 [4] 实时切换 LEFT/RIGHT 无需重启 Gazebo 窗口！） -->
    <model name="parking_blocked_board">
      <static>true</static>
      <pose>30.58 {park_board_y:.3f} 0.25 0 0 0</pose>
      <link name="pboard_link">
        <visual name="vis">
          <geometry><box><size>0.03 0.40 0.50</size></box></geometry>
          <material><ambient>0.04 0.24 0.88 1</ambient><diffuse>0.06 0.36 0.98 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 室外真实 3D 遮阳棚/树木投射硬阴影（把真实 3D 太阳斜影打在斑马线与 4 号区入口附近） + 紧贴白线外侧的 3D 蓝帐篷 -->
    <model name="outdoor_shadows_and_tents">
      <static>true</static>
      <link name="env_link">
        <!-- 遮阳棚/树冠 1：位于斑马线旁 (x=15.5, y=-1.3)，由斜射太阳向斑马线半幅投射真实 3D 阴影 -->
        <visual name="canopy_zebra">
          <pose>15.6 -1.15 1.85 0 0 0</pose>
          <geometry><box><size>1.4 1.3 0.08</size></box></geometry>
          <material><ambient>0.12 0.30 0.14 1</ambient><diffuse>0.15 0.38 0.16 1</diffuse></material>
        </visual>
        <visual name="trunk_zebra">
          <pose>15.6 -1.65 0.90 0 0 0</pose>
          <geometry><cylinder><radius>0.06</radius><length>1.80</length></cylinder></geometry>
          <material><diffuse>0.32 0.22 0.14 1</diffuse></material>
        </visual>
        <!-- 紧贴 4 号停车区白线外侧的 3D 蓝色帐篷 (y=-1.25m & y=+1.25m)，检验本道走廊门控屏蔽干扰 -->
        <visual name="blue_tent_right">
          <pose>30.8 -1.35 0.55 0 0 0</pose>
          <geometry><box><size>1.2 0.70 1.10</size></box></geometry>
          <material><ambient>0.05 0.25 0.85 1</ambient><diffuse>0.08 0.34 0.94 1</diffuse></material>
        </visual>
        <visual name="blue_tent_left">
          <pose>29.8 1.40 0.55 0 0 0</pose>
          <geometry><box><size>1.1 0.65 1.10</size></box></geometry>
          <material><ambient>0.05 0.25 0.85 1</ambient><diffuse>0.08 0.34 0.94 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- 引入 XT-NetRC 1:1 车模（停于 2 号区 x=5.80m 待发车） -->
    <include>
      <uri>model://xt_netrc_2026</uri>
      <pose>5.80 0 0.05 0 0 0</pose>
    </include>
  </world>
</sdf>
"""


def main():
    parser = argparse.ArgumentParser(description="生成 2026 官方标准 1-2-3-4 田径场 Gazebo SDF 1.9 世界")
    parser.add_argument("--blocked-slot", choices=["LEFT", "RIGHT"], default="LEFT")
    parser.add_argument("--track-color", choices=["red", "blue"], default="red")
    parser.add_argument("--sun-mode", choices=["sunny", "glare", "cloudy", "sunset"], default="sunny")
    parser.add_argument("--cone-jitter", type=float, default=0.0, help="双锥桶位置随机抖动幅度 (m, 如 0.05)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="sim/worlds/smartcar_track_2026.sdf")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = args.out if os.path.isabs(args.out) else os.path.join(project_root, args.out)
    sdf = build_sdf(
        blocked_slot=args.blocked_slot,
        track_color=args.track_color,
        sun_mode=args.sun_mode,
        cone_jitter=args.cone_jitter,
        seed=args.seed,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(sdf)
    print(
        f"[build_gz_world] 已生成官方 1-2-3-4 赛道 -> {out_path} "
        f"(color={args.track_color}, blocked={args.blocked_slot}, sun={args.sun_mode}, jitter={args.cone_jitter:.2f}m)"
    )


if __name__ == "__main__":
    main()
