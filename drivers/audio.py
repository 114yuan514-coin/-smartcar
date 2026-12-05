#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地大音量非阻塞语音播报模块
全程非阻塞设计：使用 subprocess.Popen 后台异步播放 cheer.wav，绝不卡死主循环。
"""

import os
import shutil
import subprocess


class VoicePlayer:
    def __init__(self, cfg: dict, project_root: str = ".", sim_mode: bool = True):
        self.sim_mode = sim_mode
        v = cfg["voice"]
        wav_rel = v["wav_path"]
        self.wav_path = wav_rel if os.path.isabs(wav_rel) else os.path.join(project_root, wav_rel)
        self.expected_text = v["expected_text"]
        self._proc = None
        self.play_count = 0

    def exists(self) -> bool:
        return os.path.isfile(self.wav_path) and os.path.getsize(self.wav_path) > 44

    def play_async(self) -> bool:
        """非阻塞触发播报，立即返回，绝不阻塞状态机主循环。"""
        self.play_count += 1
        if self.sim_mode:
            return True
        if not self.exists():
            return False

        # Linux/Ubuntu 优先使用 aplay，避免阻塞且兼容 ALSA 功放
        aplay_bin = shutil.which("aplay")
        if aplay_bin:
            self._proc = subprocess.Popen(
                [aplay_bin, "-q", self.wav_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        return False
