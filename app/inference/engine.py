"""YOLO推理引擎 - 单例模式"""
import threading
from pathlib import Path
import numpy as np
from typing import List, Dict, Any, Optional
from app.config import settings
from app.utils.logger import logger


class InferenceEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, model_name: str = None):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, model_name: str = None):
        if self._initialized:
            return
        self.model_name = model_name or settings.DEFAULT_MODEL
        self.model = None
        self.device = None
        self._load_model()
        self._initialized = True

    def _load_model(self):
        """加载YOLO模型"""
        try:
            import torch

            # PyTorch 2.6+ 兼容：把 torch.load 默认行为改回 weights_only=False
            # 因为 ultralytics 内部调用 torch.load 时没有传这个参数
            import torch.serialization
            torch.serialization.DEFAULT_WEIGHTS_ONLY = False

            from ultralytics import YOLO

            # 设备选择
            if settings.DEVICE == "auto":
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = settings.DEVICE

            # 模型路径
            model_path = Path(settings.MODEL_PATH) / f"{self.model_name}.pt"
            model_file = str(model_path) if model_path.exists() else f"{self.model_name}.pt"

            logger.info(f"加载模型: {model_file}")
            self.model = YOLO(model_file)
            self.model.to(self.device)

            logger.info(f"模型加载完成: {self.model_name} on {self.device}")

        except ImportError as e:
            logger.warning(f"ultralytics未安装: {e}")
            self.device = "cpu"

    def infer(
        self,
        frame: np.ndarray,
        min_confidence: float = None,
        target_classes: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        if self.model is None:
            return []
        conf = min_confidence or settings.DEFAULT_CONFIDENCE
        try:
            results = self.model(frame, conf=conf, verbose=False)
            return self._parse_results(results, target_classes)
        except Exception as e:
            logger.error(f"推理失败: {e}")
            return []

    def _parse_results(
        self, results, target_classes=None
    ) -> List[Dict[str, Any]]:
        detections = []
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_name = r.names[int(box.cls[0])]
                if target_classes and cls_name not in target_classes:
                    continue
                detections.append({
                    "class": cls_name,
                    "confidence": round(float(box.conf[0]), 4),
                    "box": {
                        "x1": round(float(box.xyxy[0][0]), 1),
                        "y1": round(float(box.xyxy[0][1]), 1),
                        "x2": round(float(box.xyxy[0][2]), 1),
                        "y2": round(float(box.xyxy[0][3]), 1),
                    },
                })
        return detections

    @property
    def is_ready(self) -> bool:
        return self.model is not None


def get_engine(model_name: str = None) -> InferenceEngine:
    return InferenceEngine(model_name)