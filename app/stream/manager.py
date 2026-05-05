"""流管理器 - 管理活跃的视频流推理任务"""
import asyncio
import time
from typing import Dict, Set, Optional
from dataclasses import dataclass, field
from enum import Enum
from fastapi import WebSocket
from app.config import settings
from app.utils.logger import logger
from app.stream.reconnect import ReconnectController


class StreamStatus(str, Enum):
    STARTING = "starting"
    CONNECTED = "connected"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"
    STOPPED = "stopped"


@dataclass
class ClientOptions:
    send_detections: bool = True
    min_confidence: float = 0.5
    target_classes: Optional[list] = None
    skip_frames: int = 0


@dataclass
class StreamTask:
    stream_id: str
    rtsp_url: str
    status: StreamStatus = StreamStatus.STARTING
    task: Optional[asyncio.Task] = None
    clients: Dict[WebSocket, ClientOptions] = field(default_factory=dict)
    retry_count: int = 0
    config: dict = field(default_factory=dict)
    started_at: float = 0.0
    total_frames: int = 0
    current_fps: float = 0.0


class StreamManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self.streams: Dict[str, StreamTask] = {}
        self._initialized = True

    async def start_stream(self, stream_id: str, config: dict):
        """启动一个视频流的实时推理"""
        if stream_id in self.streams:
            logger.warning(f"流已存在: {stream_id}")
            return

        task = StreamTask(
            stream_id=stream_id,
            rtsp_url=config["rtsp_url"],
            config=config,
        )
        self.streams[stream_id] = task
        task.task = asyncio.create_task(self._run_stream(task))
        task.started_at = asyncio.get_event_loop().time()
        logger.info(f"流任务已创建: {stream_id}")

    async def _run_stream(self, task: StreamTask):
        """流推理主循环"""
        import cv2
        from app.inference.engine import get_engine

        logger.info(f"[{task.stream_id}] 开始拉流: {task.rtsp_url}")

        # 加载模型
        engine = get_engine(task.config.get("model"))

        skip_frames = task.config.get("skip_frames", 2)
        min_confidence = task.config.get("min_confidence", 0.5)
        target_classes = task.config.get("target_classes")

        frame_count = 0
        fps_start_time = time.time()
        fps_frame_count = 0

        while task.status not in [StreamStatus.STOPPED, StreamStatus.FAILED]:
            cap = cv2.VideoCapture(task.rtsp_url)

            if not cap.isOpened():
                logger.error(f"[{task.stream_id}] 无法打开视频流")
                task.status = StreamStatus.DISCONNECTED
                await self._broadcast_status(task, "stream_disconnected", "视频流连接失败")

                # 重连
                reconnect_controller = ReconnectController()

                def try_connect():
                    test_cap = cv2.VideoCapture(task.rtsp_url)
                    ok = test_cap.isOpened()
                    test_cap.release()
                    return ok

                success = await reconnect_controller.execute(
                    connect_fn=try_connect,
                    on_state_change=lambda state, retries: logger.info(
                        f"[{task.stream_id}] 重连状态: {state.value}, 第{retries+1}次"
                    ),
                )

                if success:
                    task.status = StreamStatus.CONNECTED
                    await self._broadcast_status(task, "stream_reconnected", "重连成功")
                    continue
                else:
                    task.status = StreamStatus.FAILED
                    await self._broadcast_status(task, "stream_failed", "重连失败，流已终止")
                    return

            task.status = StreamStatus.CONNECTED
            await self._broadcast_status(task, "stream_connected", "视频流连接成功")

            try:
                while task.status == StreamStatus.CONNECTED:
                    ret, frame = cap.read()
                    if not ret:
                        logger.warning(f"[{task.stream_id}] 读取帧失败，可能断开")
                        break

                    frame_count += 1

                    # 跳帧
                    if skip_frames > 0 and frame_count % (skip_frames + 1) != 0:
                        continue

                    # 推理
                    detections = engine.infer(
                        frame,
                        min_confidence=min_confidence,
                        target_classes=target_classes,
                    )

                    # 计算 FPS
                    fps_frame_count += 1
                    elapsed = time.time() - fps_start_time
                    if elapsed >= 2.0:
                        task.current_fps = round(fps_frame_count / elapsed, 1)
                        fps_frame_count = 0
                        fps_start_time = time.time()

                    task.total_frames = frame_count

                    # 广播给所有客户端（根据各自的订阅过滤）
                    if task.clients:
                        await self._broadcast_detections(task, frame_count, detections)

                    # 让出控制权，避免阻塞事件循环
                    await asyncio.sleep(0)

            except Exception as e:
                logger.error(f"[{task.stream_id}] 推理循环异常: {e}")
            finally:
                cap.release()

            # 如果不是主动停止，尝试重连
            if task.status == StreamStatus.CONNECTED:
                task.status = StreamStatus.DISCONNECTED
                await self._broadcast_status(task, "stream_disconnected", "视频流断开")
                await asyncio.sleep(2)
            else:
                break

        logger.info(f"[{task.stream_id}] 流推理结束, 共处理 {frame_count} 帧")

    async def _broadcast_status(self, task: StreamTask, event: str, message: str):
        """广播流状态"""
        msg = {
            "type": "status",
            "stream_id": task.stream_id,
            "event": event,
            "message": message,
            "fps": task.current_fps,
            "timestamp": time.time(),
        }
        await self.broadcast(task.stream_id, msg)

    async def _broadcast_detections(self, task: StreamTask, frame_count: int, detections: list):
        """向每个客户端广播检测结果（根据各自订阅过滤）"""
        base_msg = {
            "type": "detection",
            "stream_id": task.stream_id,
            "frame_id": frame_count,
            "fps": task.current_fps,
            "timestamp": time.time(),
        }

        for ws, opts in list(task.clients.items()):
            if not opts.send_detections:
                continue

            # 根据客户端订阅过滤
            client_detections = detections
            if opts.target_classes:
                client_detections = [
                    d for d in detections if d["class"] in opts.target_classes
                ]
            if opts.min_confidence > 0:
                client_detections = [
                    d for d in client_detections if d["confidence"] >= opts.min_confidence
                ]

            msg = {**base_msg, "detections": client_detections}
            try:
                await ws.send_json(msg)
            except Exception:
                task.clients.pop(ws, None)

    async def stop_stream(self, stream_id: str):
        """停止流推理"""
        task = self.streams.get(stream_id)
        if not task:
            return

        task.status = StreamStatus.STOPPED
        if task.task and not task.task.done():
            task.task.cancel()

        await self._broadcast_status(task, "stream_stopped", "流已被主动停止")

        # 清理客户端
        for ws in list(task.clients.keys()):
            try:
                await ws.close()
            except Exception:
                pass
        task.clients.clear()

        self.streams.pop(stream_id, None)
        logger.info(f"流已停止: {stream_id}")

    async def register_client(self, stream_id: str, websocket: WebSocket):
        """注册WebSocket客户端"""
        task = self.streams.get(stream_id)
        if task:
            task.clients[websocket] = ClientOptions()
            logger.info(f"客户端注册: stream={stream_id}, 当前客户端数={len(task.clients)}")

    async def unregister_client(self, stream_id: str, websocket: WebSocket):
        """移除WebSocket客户端"""
        task = self.streams.get(stream_id)
        if task:
            task.clients.pop(websocket, None)
            logger.info(f"客户端移除: stream={stream_id}, 剩余客户端数={len(task.clients)}")

    async def update_client_options(
        self, stream_id: str, websocket: WebSocket, options: dict
    ):
        """更新客户端订阅选项"""
        task = self.streams.get(stream_id)
        if task and websocket in task.clients:
            opts = task.clients[websocket]
            if "send_detections" in options:
                opts.send_detections = options["send_detections"]
            if "min_confidence" in options:
                opts.min_confidence = options["min_confidence"]
            if "target_classes" in options:
                opts.target_classes = options["target_classes"]
            if "skip_frames" in options:
                opts.skip_frames = options["skip_frames"]

    async def broadcast(self, stream_id: str, message: dict):
        """向流的所有客户端广播消息"""
        task = self.streams.get(stream_id)
        if not task:
            return
        for ws in list(task.clients.keys()):
            try:
                await ws.send_json(message)
            except Exception:
                task.clients.pop(ws, None)

    def get_stream(self, stream_id: str) -> Optional[StreamTask]:
        """获取流任务"""
        return self.streams.get(stream_id)

    def list_streams(self) -> list:
        """列出所有活跃流"""
        return [
            {
                "stream_id": s.stream_id,
                "status": s.status.value,
                "rtsp_url": s.rtsp_url,
                "clients": len(s.clients),
                "total_frames": s.total_frames,
                "current_fps": s.current_fps,
            }
            for s in self.streams.values()
        ]


# 全局实例
stream_manager = StreamManager()