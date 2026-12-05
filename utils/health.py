#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车端系统体检 & 中国电信 5G 合规审查器（防判局域网 +200s & 防暴晒 >75°C 降频）
"""

import ipaddress
import os
import platform
import shutil


def audit_5g_compliance(wifi_on: bool, default_dev: str, target_ip: str,
                        cloud_ip_mode: str = "real", carrier: str = "china_telecom_5g"):
    """
    校验 5G 合规性（防止正式赛踩“局域网 +200s”红线）：
      - 模拟模式 (cloud_ip_mode == "simulated") 允许 RFC5737 模拟公网 IP (如 203.0.113.10) 通过并给出醒目提示；
      - 正式模式必须关闭 Wi-Fi、默认出口走 5G 网卡 (wwan0/usb0/rmnet*)、目标地址为合法公网 IP。
    """
    issues = []
    if wifi_on:
        issues.append("Wi-Fi 未关闭（赛前必须执行 nmcli radio wifi off）")
    if default_dev.startswith(("wl", "wlan")):
        issues.append(f"默认路由出口为 Wi-Fi 网卡 {default_dev}（电信 5G 必须走 wwan0/usb0）")

    try:
        ip_obj = ipaddress.ip_address(target_ip)
        is_sim_rfc5737 = ip_obj in ipaddress.ip_network("203.0.113.0/24") or ip_obj in ipaddress.ip_network("198.51.100.0/24")
        if ip_obj.is_private or ip_obj.is_loopback:
            if cloud_ip_mode != "simulated":
                issues.append(f"目标地址 {target_ip} 属于内网/回环 IP（正式赛必须填写公网云服务器 IP）")
        elif is_sim_rfc5737 and cloud_ip_mode != "simulated":
            issues.append(f"目标地址 {target_ip} 仍是模拟公网 IP，正式赛前必须替换为真实云服公网 IP")
    except ValueError:
        issues.append(f"非法 IP 地址: {target_ip}")

    if issues:
        return False, f"[{carrier}] 合规未通过: " + "；".join(issues)

    mode_note = "（模拟云IP演练态，买到真云服后仅改1个IP）" if cloud_ip_mode == "simulated" else "（正式公网赛场态）"
    return True, f"[{carrier}] 合规通过 {mode_note}: Wi-Fi已关 + 网卡={default_dev} + 云IP={target_ip}"


def check_system_health(warn_temp_c: float = 75.0, min_disk_free_gb: float = 2.0) -> dict:
    """跨平台（Linux/Windows）读取磁盘剩余空间与 SoC 温度。"""
    usage = shutil.disk_usage(os.getcwd())
    free_gb = usage.free / (1024 ** 3)
    disk_ok = free_gb >= min_disk_free_gb

    temps = []
    if platform.system() == "Linux":
        tz_root = "/sys/class/thermal"
        if os.path.isdir(tz_root):
            for name in sorted(os.listdir(tz_root)):
                tfile = os.path.join(tz_root, name, "temp")
                if os.path.isfile(tfile):
                    try:
                        with open(tfile, "r", encoding="utf-8") as f:
                            temps.append((name, int(f.read().strip()) / 1000.0))
                    except (OSError, ValueError):
                        pass

    max_temp = max((t for _, t in temps), default=None)
    temp_ok = True if max_temp is None else (max_temp < warn_temp_c)

    return {
        "os": platform.system(),
        "disk_free_gb": round(free_gb, 2),
        "disk_ok": disk_ok,
        "temps": temps[:4],
        "max_temp_c": max_temp,
        "temp_ok": temp_ok,
    }
