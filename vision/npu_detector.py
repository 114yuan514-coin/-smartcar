#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
6 TOPS NPU 异步插件推理适配层（与 NpuHsvDualInsurance 双保险无缝直连）
设计铁律：
  - 未放入实车模型权重 (models/*.rknn 或 models/*.onnx) 时零开销返回 available=False，自动走 HSV 主链路；
  - 实车到货放入训练好的锥桶/蓝挡板轻量 YOLO 模型后，无需改 main.py 或 race_fsm.py，零改主代码即插即用；
  - 单帧推理耗时超过 config.vision.max_ai_infer_ms (80ms) 时由 NpuHsvDualInsurance 自动无感回退 HSV！
"""

import os
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


class AsyncNpuDetector:
    """
    6 TOPS NPU 真正异步推理插件（后台守护线程丢旧留新 + 零阻塞主循环）：
      - 输出 (ai_ok, infer_ms, cone_boxes, board_boxes)，框格式 [(x1, y1, x2, y2), ...]；
      - 未部署模型权重时 available=False，零线程开销自动走纯 HSV；
      - 部署 YOLOv8n/v5n .rknn 或 .onnx 后自动启用后台异步推理，主循环永不因 80ms 推理卡顿！
    """

    def __init__(self, cfg: dict):
        v = cfg.get("vision", {})
        self.model_path = str(v.get("npu_model_path", "") or "").strip()
        self.conf_thresh = float(v.get("ai_conf_thresh", 0.35))
        self.nms_iou = float(v.get("ai_nms_iou", 0.45))
        self.input_size = int(v.get("ai_input_size", 640))
        self.result_ttl_sec = float(v.get("ai_result_ttl_sec", 0.25))
        self.backend = "NONE"
        self._runtime = None
        self._mock_fn = None

        self._lock = threading.Lock()
        self._pending_frame = None
        self._frame_ev = threading.Event()
        self._stop_ev = threading.Event()
        self._worker = None
        self._latest_res = (False, 0.0, [], [])
        self._latest_ts = 0.0
        self._try_load_model()

    def _try_load_model(self):
        if not self.model_path or not os.path.isfile(self.model_path):
            self.backend = "NONE"
            return
        ext = os.path.splitext(self.model_path)[1].lower()
        if ext == ".rknn":
            try:
                from rknnlite.api import RKNNLite  # type: ignore
                rknn = RKNNLite()
                if rknn.load_rknn(self.model_path) == 0 and rknn.init_runtime() == 0:
                    self._runtime = rknn
                    self.backend = "RKNN"
                    self.start_async()
                    return
            except Exception:
                self.backend = "NONE"
        elif ext == ".onnx":
            try:
                import onnxruntime as ort  # type: ignore
                self._runtime = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
                self.backend = "ONNX"
                self.start_async()
                return
            except Exception:
                self.backend = "NONE"

    @property
    def available(self) -> bool:
        return (self._runtime is not None) or (self._mock_fn is not None)

    def attach_mock_provider(self, fn):
        """供仿真与单元测试注入模拟 NPU 检测函数：fn(frame) -> (ok, infer_ms, cone_boxes, board_boxes)。"""
        self._mock_fn = fn
        self.backend = "MOCK" if fn is not None else "NONE"

    def start_async(self):
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_ev.clear()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def stop(self):
        self._stop_ev.set()
        self._frame_ev.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=0.5)
        self._worker = None

    @staticmethod
    def _letterbox(frame, target_size: int):
        h, w = frame.shape[:2]
        scale = min(float(target_size) / max(1, w), float(target_size) / max(1, h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
        pad_x = (target_size - nw) // 2
        pad_y = (target_size - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        return canvas, scale, pad_x, pad_y

    def _postprocess_yolo(self, raw_out, scale: float, pad_x: int, pad_y: int, orig_w: int, orig_h: int):
        """标准 YOLOv8 (1, 4+nc, N) 轻量解码 + cv2.dnn.NMSBoxes 后处理（class 0: cone, class 1: blue_board）。"""
        arr = np.asarray(raw_out)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or min(arr.shape) < 1:
            return [], []
        # 兼容 (4+nc, N) 与 (N, 4+nc) 两种布局（包括极小锚框数 N<5 的测试输入）
        if arr.shape[1] < 5 and arr.shape[0] >= 5:
            arr = arr.T
        elif arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
            arr = arr.T
        if arr.shape[1] < 5:
            return [], []
        xywh = arr[:, :4]
        cls_scores = arr[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(cls_ids)), cls_ids]
        keep = confs >= self.conf_thresh
        if not np.any(keep):
            return [], []

        xywh, cls_ids, confs = xywh[keep], cls_ids[keep], confs[keep]
        boxes_xywh = []
        boxes_xyxy = []
        for (cx, cy, bw, bh) in xywh:
            x1 = max(0.0, min(float(orig_w), (cx - bw * 0.5 - pad_x) / max(1e-6, scale)))
            y1 = max(0.0, min(float(orig_h), (cy - bh * 0.5 - pad_y) / max(1e-6, scale)))
            x2 = max(0.0, min(float(orig_w), (cx + bw * 0.5 - pad_x) / max(1e-6, scale)))
            y2 = max(0.0, min(float(orig_h), (cy + bh * 0.5 - pad_y) / max(1e-6, scale)))
            boxes_xywh.append([int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))])
            boxes_xyxy.append((x1, y1, x2, y2))

        idxs = cv2.dnn.NMSBoxes(boxes_xywh, [float(c) for c in confs], self.conf_thresh, self.nms_iou)
        cone_boxes, board_boxes = [], []
        if len(idxs) > 0:
            for idx in np.asarray(idxs).flatten():
                cid = int(cls_ids[idx])
                if cid == 0:
                    cone_boxes.append(boxes_xyxy[idx])
                elif cid == 1:
                    board_boxes.append(boxes_xyxy[idx])
        return cone_boxes, board_boxes

    def _run_runtime_sync(self, frame) -> tuple:
        if cv2 is None or np is None or self._runtime is None:
            return False, 0.0, [], []
        t0 = time.monotonic()
        try:
            orig_h, orig_w = frame.shape[:2]
            inp, scale, pad_x, pad_y = self._letterbox(frame, self.input_size)
            rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
            if self.backend == "RKNN":
                outputs = self._runtime.inference(inputs=[np.expand_dims(rgb, axis=0)])
            elif self.backend == "ONNX":
                blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
                in_name = self._runtime.get_inputs()[0].name
                outputs = self._runtime.run(None, {in_name: blob})
            else:
                return False, 0.0, [], []
            cone_boxes, board_boxes = self._postprocess_yolo(outputs[0], scale, pad_x, pad_y, orig_w, orig_h)
            infer_ms = (time.monotonic() - t0) * 1000.0
            return True, infer_ms, cone_boxes, board_boxes
        except Exception:
            infer_ms = (time.monotonic() - t0) * 1000.0
            return False, infer_ms, [], []

    def _worker_loop(self):
        while not self._stop_ev.is_set():
            triggered = self._frame_ev.wait(timeout=0.2)
            if self._stop_ev.is_set():
                break
            if not triggered:
                continue
            self._frame_ev.clear()
            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None
            if frame is None:
                continue
            res = self._run_runtime_sync(frame)
            with self._lock:
                self._latest_res = res
                self._latest_ts = time.monotonic()

    def submit(self, frame):
        """非阻塞提交最新帧给后台 NPU 线程（单槽覆盖，丢旧留新）。"""
        if frame is None or getattr(frame, "size", 0) == 0 or self._runtime is None:
            return
        with self._lock:
            self._pending_frame = frame.copy()
        self._frame_ev.set()

    def get_latest(self, now_t: float = None) -> tuple:
        """非阻塞读取最新异步推理结果；超过 TTL 视为失效自动回退 HSV。"""
        now = time.monotonic() if now_t is None else float(now_t)
        with self._lock:
            if self._latest_ts <= 0.0 or (now - self._latest_ts) > self.result_ttl_sec:
                return False, 0.0, [], []
            return self._latest_res

    def infer(self, frame) -> tuple:
        """
        返回 (ai_ok: bool, infer_ms: float, cone_boxes: list, board_boxes: list)。
        - mock 模式直接同步调用测试桩；
        - 实车 RKNN/ONNX 模式走后台异步线程提交并读取最新结果，绝不阻塞主循环！
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return False, 0.0, [], []
        if self._mock_fn is not None:
            try:
                return self._mock_fn(frame)
            except Exception:
                return False, 999.0, [], []
        if self._runtime is None:
            return False, 0.0, [], []
        self.submit(frame)
        return self.get_latest()
