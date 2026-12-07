#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车端系统体检 & 中国电信 5G 合规审查器（防判局域网 +200s & 防暴晒 >75°C 降频）
"""

import ipaddress
import os
import platform
import shutil
import subprocess


def probe_runtime_network_state(target_ip: str = "223.5.5.5") -> dict:
    """
    在 Linux 车端实时探测 Wi-Fi 开关状态与默认路由出口网卡（绝不依赖 JSON 静态字段自欺欺人！）。
    返回: {"os", "probed", "wifi_on", "default_dev", "detail"}
    """
    sys_name = platform.system()
    if sys_name != "Linux":
        return {
            "os": sys_name,
            "probed": False,
            "wifi_on": None,
            "default_dev": None,
            "detail": f"当前系统为 {sys_name}（非车端 Linux），未探测本机网卡",
        }

    wifi_on = None
    wifi_src = "unknown"

    # 1. 优先用 nmcli 检测 Wi-Fi 射频总开关
    if shutil.which("nmcli"):
        try:
            cp = subprocess.run(
                ["nmcli", "radio", "wifi"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            out = (cp.stdout or "").strip().lower()
            if out in ("enabled", "on"):
                wifi_on = True
                wifi_src = "nmcli"
            elif out in ("disabled", "off"):
                wifi_on = False
                wifi_src = "nmcli"
        except (OSError, subprocess.SubprocessError):
            pass

    # 兜底：扫描 /sys/class/net/wl* 接口状态
    if wifi_on is None and os.path.isdir("/sys/class/net"):
        wl_ifaces = [n for n in sorted(os.listdir("/sys/class/net")) if n.startswith(("wl", "wlan"))]
        if not wl_ifaces:
            wifi_on = False
            wifi_src = "sysfs(no-wlan)"
        else:
            any_up = False
            for iface in wl_ifaces:
                op_file = os.path.join("/sys/class/net", iface, "operstate")
                try:
                    with open(op_file, "r", encoding="utf-8") as f:
                        if f.read().strip().lower() == "up":
                            any_up = True
                            break
                except OSError:
                    continue
            wifi_on = any_up
            wifi_src = f"sysfs({','.join(wl_ifaces)})"

    # 2. 探测去往目标公网 IP（或默认路由）的实际出口网卡
    default_dev = None
    route_src = "unknown"
    ip_bin = shutil.which("ip")
    if ip_bin:
        probe_cmds = []
        if target_ip:
            probe_cmds.append([ip_bin, "route", "get", str(target_ip)])
        probe_cmds.append([ip_bin, "route", "show", "default"])
        for cmd in probe_cmds:
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=1.5, check=False)
                tokens = (cp.stdout or "").split()
                if "dev" in tokens:
                    idx = tokens.index("dev")
                    if idx + 1 < len(tokens):
                        default_dev = tokens[idx + 1]
                        route_src = " ".join(cmd[1:3])
                        break
            except (OSError, subprocess.SubprocessError):
                continue

    return {
        "os": sys_name,
        "probed": True,
        "wifi_on": wifi_on,
        "default_dev": default_dev,
        "detail": f"wifi={wifi_on}({wifi_src}), dev={default_dev}({route_src})",
    }


def audit_5g_compliance(wifi_on, default_dev: str, target_ip: str,
                        cloud_ip_mode: str = "real", carrier: str = "china_telecom_5g",
                        expected_dev: str = None, require_live_probe: bool = False):
    """
    校验 5G 合规性（防止正式赛踩“局域网 +200s”红线）：
      - 模拟模式 (cloud_ip_mode == "simulated") 允许 RFC5737 模拟公网 IP (如 203.0.113.10) 通过并给出醒目提示；
      - 正式模式必须关闭 Wi-Fi、默认出口走 5G 网卡 (wwan0/usb0/rmnet*)、目标地址为合法公网 IP；
      - wifi_on=None 表示离线静态配置检查（未探测实机网卡），绝不伪报“Wi-Fi已关”；
        当 require_live_probe=True 时必须实测到本机 Wi-Fi 关闭与真实出口网卡。
    """
    issues = []
    if wifi_on is True:
        issues.append("Wi-Fi 未关闭（赛前必须执行 nmcli radio wifi off）")
    elif wifi_on is None and require_live_probe:
        issues.append("未能实测本机 Wi-Fi 状态（正式赛必须在车端 Linux 执行实时网卡核验）")

    dev_str = str(default_dev or "").strip()
    if not dev_str:
        if cloud_ip_mode == "real":
            issues.append("未检测到有效默认路由出口网卡（请检查 5G 模组拨号）")
    elif dev_str.startswith(("wl", "wlan")):
        issues.append(f"默认路由出口为 Wi-Fi 网卡 {dev_str}（电信 5G 必须走 wwan0/usb0）")
    elif cloud_ip_mode == "real" and expected_dev and dev_str != expected_dev:
        if not dev_str.startswith(("wwan", "usb", "rmnet", "ppp")):
            issues.append(f"实际出口网卡为 {dev_str}（非 5G 蜂窝网卡，配置期望为 {expected_dev}）")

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
    wifi_note = "Wi-Fi已关(实测)" if wifi_on is False else "静态配置校验(未实测本机Wi-Fi)"
    return True, f"[{carrier}] 合规通过 {mode_note}: {wifi_note} + 网卡={dev_str or 'N/A'} + 云IP={target_ip}"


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
