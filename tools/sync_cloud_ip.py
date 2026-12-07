#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键同步云服务器公网 IP / 模式 / FRP Token 工具：
  买到真实云服务器后，运行一次即可原子更新：
    - 全部 5 份 configs/config_*.json 的 network.cloud_ip / cloud_ip_mode / frp_token
    - deploy/frpc.toml 的 serverAddr / auth.token
    - deploy/frps.toml 的 auth.token
  彻底消除手动修改 6 个文件漏改一份的赛场隐患！

用法：
  python3 tools/sync_cloud_ip.py --ip 47.100.xxx.xxx --mode real
  python3 tools/sync_cloud_ip.py --ip 47.100.xxx.xxx --mode real --token my_secret_token --dry-run
"""

import argparse
import ipaddress
import json
import os
import re
import sys


def sync_all(project_root: str, cloud_ip: str, mode: str, token: str = "", dry_run: bool = False) -> list:
    ipaddress.ip_address(cloud_ip)  # 校验 IP 格式合法性
    if mode not in ("simulated", "real"):
        raise ValueError("mode 只能为 'simulated' 或 'real'")

    updated = []
    cfg_dir = os.path.join(project_root, "configs")
    for fn in sorted(os.listdir(cfg_dir)):
        if not fn.endswith(".json"):
            continue
        p = os.path.join(cfg_dir, fn)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        net = data.setdefault("network", {})
        net["cloud_ip"] = cloud_ip
        net["cloud_ip_mode"] = mode
        if token:
            net["frp_token"] = token
        if not dry_run:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
        updated.append(f"configs/{fn}")

    frpc_path = os.path.join(project_root, "deploy", "frpc.toml")
    if os.path.isfile(frpc_path):
        with open(frpc_path, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = re.sub(r'(?m)^serverAddr\s*=\s*"[^"]*"', f'serverAddr = "{cloud_ip}"', txt)
        if token:
            txt = re.sub(r'(?m)^auth\.token\s*=\s*"[^"]*"', f'auth.token = "{token}"', txt)
        if not dry_run:
            with open(frpc_path, "w", encoding="utf-8") as f:
                f.write(txt)
        updated.append("deploy/frpc.toml")

    frps_path = os.path.join(project_root, "deploy", "frps.toml")
    if token and os.path.isfile(frps_path):
        with open(frps_path, "r", encoding="utf-8") as f:
            txt = f.read()
        txt = re.sub(r'(?m)^auth\.token\s*=\s*"[^"]*"', f'auth.token = "{token}"', txt)
        if not dry_run:
            with open(frps_path, "w", encoding="utf-8") as f:
                f.write(txt)
        updated.append("deploy/frps.toml")

    return updated


def main():
    parser = argparse.ArgumentParser(description="一键同步云服务器 IP、模式与 FRP Token 到全部配置")
    parser.add_argument("--ip", required=True, help="目标云服务器公网 IP")
    parser.add_argument("--mode", choices=["simulated", "real"], default="real", help="cloud_ip_mode (默认 real)")
    parser.add_argument("--token", default="", help="可选：同步更新 frp_token")
    parser.add_argument("--dry-run", action="store_true", help="仅预演检查，不写入文件")
    args = parser.parse_args()

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sync_all(project_root, args.ip, args.mode, token=args.token, dry_run=args.dry_run)
    prefix = "[dry-run 预演]" if args.dry_run else "[同步完成]"
    print(f"{prefix} cloud_ip={args.ip}, cloud_ip_mode={args.mode}, token={'UPDATED' if args.token else 'KEEP'}")
    for rel in files:
        print(f"  - {rel}")


if __name__ == "__main__":
    main()
