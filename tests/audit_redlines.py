#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
8 条上车红线自动扫雷器（等效并增强路线图 grep 扫雷命令）
等价命令：
  grep -rnE 'sleep|usleep|imwrite|VideoCapture|system\(' ~/smartcar_2026/

检查项：
  1. 主工程代码 (main.py, config_launcher.py, drivers/, net/, vision/, fsm/, utils/) 严禁出现阻塞 sleep/usleep/os.system；
  2. 严禁出现硬编码 /dev/video0 等设备号；
  3. 严禁主循环出现每帧 imwrite/VideoWriter；
  4. VideoCapture 仅允许出现在底层 drivers/camera.py；
  5. 所有 configs/*.json 均必须通过 config_launcher.validate_config() 安检。
"""

import ast
import json
import os
import re
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config_launcher import validate_config

CORE_TARGETS = [
    "main.py",
    "config_launcher.py",
    "drivers",
    "net",
    "vision",
    "fsm",
    "utils",
]

FORBIDDEN_PATTERNS = [
    ("阻塞sleep/usleep (红线1)", re.compile(r"\b(time\.sleep|sleep|usleep)\s*\(")),
    ("os.system调用 (红线1/安全)", re.compile(r"\bos\.system\s*\(")),
    ("主循环imwrite/VideoWriter (红线8)", re.compile(r"\b(imwrite|VideoWriter)\s*\(")),
    ("硬编码/dev/video* (红线4)", re.compile(r"/dev/video\d+")),
]


def iter_py_files():
    for rel in CORE_TARGETS:
        full = os.path.join(PROJECT_ROOT, rel)
        if os.path.isfile(full) and full.endswith(".py"):
            yield rel, full
        elif os.path.isdir(full):
            for dirpath, _, filenames in os.walk(full):
                for fn in sorted(filenames):
                    if fn.endswith(".py"):
                        p = os.path.join(dirpath, fn)
                        yield os.path.relpath(p, PROJECT_ROOT).replace("\\", "/"), p


def main():
    violations = []
    vc_hits = []

    for rel, full in iter_py_files():
        with open(full, "r", encoding="utf-8") as f:
            src_text = f.read()
        # 2026 XT-NetRC 实车系统为 Ubuntu 20.04 + Python 3.8：强制校验 AST 兼容 Python 3.8 语法！
        try:
            ast.parse(src_text, filename=rel, feature_version=(3, 8))
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno} [Python 3.8 语法不兼容] -> {exc.msg}")
        for lineno, raw in enumerate(src_text.splitlines(), 1):
            # 忽略纯注释行
            code = raw.split("#", 1)[0]
            if not code.strip():
                continue
            for rule_name, pat in FORBIDDEN_PATTERNS:
                if pat.search(code):
                    violations.append(f"{rel}:{lineno} [{rule_name}] -> {raw.strip()}")
            if "VideoCapture" in code:
                vc_hits.append(f"{rel}:{lineno}")
                if rel != "drivers/camera.py":
                    violations.append(f"{rel}:{lineno} [VideoCapture越界调用] 仅允许在 drivers/camera.py 中打开摄像头")

    # 校验全部 JSON 配置
    cfg_dir = os.path.join(PROJECT_ROOT, "configs")
    cfg_checked = 0
    for fn in sorted(os.listdir(cfg_dir)):
        if fn.endswith(".json"):
            cfg_checked += 1
            with open(os.path.join(cfg_dir, fn), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            errs, _, _, _ = validate_config(cfg, project_root=PROJECT_ROOT, strict_real_cloud=False)
            for e in errs:
                violations.append(f"configs/{fn} [配置安检失败] -> {e}")

    print("=" * 78)
    print(f"[8 条红线自动扫雷] 已扫描核心源码 + {cfg_checked} 份场景 JSON 配置")
    print(f"  VideoCapture 唯一合法入口核验: {vc_hits}")
    if violations:
        print(f"[FAIL] 发现 {len(violations)} 处红线违规，禁止上车：")
        for v in violations:
            print("  - " + v)
        sys.exit(1)

    print("[PASS] 0 处违规！全部 8 条红线核验清零通过！")
    print("=" * 78)


if __name__ == "__main__":
    main()
