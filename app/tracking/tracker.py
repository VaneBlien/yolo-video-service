"""目标追踪封装 - ByteTrack"""
from typing import List, Dict, Any, Optional
import numpy as np
from app.utils.logger import logger


class ByteTracker:
    """ByteTrack 追踪器封装"""

    def __init__(self, fps: float = 30):
        self.fps = fps
        self._tracker = None
        self._init_tracker()

    def _init_tracker(self):
        """初始化 ByteTrack"""
        try:
            from boxmot import ByteTrack as BT

            self._tracker = BT(
                track_high_thresh=0.5,     # 高分检测阈值
                track_low_thresh=0.1,      # 低分检测阈值（二次匹配）
                new_track_thresh=0.6,      # 新轨迹创建阈值
                track_buffer=30,            # 丢失后保留帧数
                match_thresh=0.8,          # 匹配 IoU 阈值
                frame_rate=self.fps,
            )
            logger.info(f"ByteTrack 初始化完成 (fps={self.fps})")

        except ImportError:
            logger.warning("boxmot 未安装，追踪功能不可用")
            self._tracker = None

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """
        更新追踪器，为检测结果分配 track_id

        Args:
            detections: 推理引擎返回的检测列表
                        每个检测包含: class, confidence, box{x1,y1,x2,y2}
            frame: 当前帧（ByteTrack 不使用外观特征，可留空）

        Returns:
            带 track_id 的检测列表
        """
        if not self._tracker or not detections:
            # 追踪器不可用或没有检测结果时，返回无 track_id 的结果
            for d in detections:
                d["track_id"] = -1
            return detections

        # 转换为 ByteTrack 需要的输入格式: [x1, y1, x2, y2, confidence, class_id]
        dets_array = []
        for d in detections:
            b = d["box"]
            dets_array.append([
                b["x1"], b["y1"], b["x2"], b["y2"],
                d["confidence"],
                0,  # class_id 暂时不用
            ])

        if len(dets_array) == 0:
            return detections

        dets_np = np.array(dets_array) if len(dets_array) > 0 else np.empty((0, 6))

        # ByteTrack 更新，返回的 tracks 格式: [x1, y1, x2, y2, track_id, confidence, class_id, (可选)]
        try:
            tracks = self._tracker.update(dets_np, frame)
        except Exception as e:
            logger.error(f"ByteTrack 更新失败: {e}")
            for d in detections:
                d["track_id"] = -1
            return detections

        # 将 track_id 分配回原始检测结果
        # ByteTrack 返回的可能是空数组、或与输入数量不同的数组
        if tracks is None or len(tracks) == 0:
            for d in detections:
                d["track_id"] = -1
            return detections

        # 用 IoU 匹配原始检测和追踪结果
        tracked_detections = self._match_detections_to_tracks(detections, tracks)
        return tracked_detections

    def _match_detections_to_tracks(
        self,
        detections: List[Dict[str, Any]],
        tracks: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """
        将追踪结果与原始检测结果匹配

        ByteTrack 输出格式: [x1, y1, x2, y2, track_id, confidence, class_id]
        """
        def iou(box_a, box_b):
            """计算两个框的 IoU"""
            xa = max(box_a[0], box_b[0])
            ya = max(box_a[1], box_b[1])
            xb = min(box_a[2], box_b[2])
            yb = min(box_a[3], box_b[3])
            inter = max(0, xb - xa) * max(0, yb - ya)
            area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
            area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
            return inter / (area_a + area_b - inter + 1e-6)

        for det in detections:
            det_box = [det["box"]["x1"], det["box"]["y1"], det["box"]["x2"], det["box"]["y2"]]
            best_iou = 0
            best_track_id = -1

            for track in tracks:
                track_box = [track[0], track[1], track[2], track[3]]
                iou_val = iou(det_box, track_box)
                if iou_val > best_iou and iou_val > 0.5:
                    best_iou = iou_val
                    best_track_id = int(track[4])  # track_id 在第 4 列

            det["track_id"] = best_track_id

        return detections

    def reset(self):
        """重置追踪器状态"""
        if self._tracker:
            self._tracker.reset()
            logger.info("ByteTrack 追踪器已重置")

    @property
    def is_ready(self) -> bool:
        return self._tracker is not None