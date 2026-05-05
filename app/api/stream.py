"""流推理管理接口"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, List
import uuid
from app.utils.logger import logger
from app.stream import stream_manager

router = APIRouter()


class StreamStartRequest(BaseModel):
    rtsp_url: str = Field(..., description="RTSP/RTMP 流地址")
    model: str = Field("yolov8n")
    min_confidence: float = Field(0.5, ge=0.0, le=1.0)
    target_classes: Optional[List[str]] = Field(None)
    skip_frames: int = Field(2, ge=0, description="跳帧间隔，0=不跳帧")


class StreamStartResponse(BaseModel):
    stream_id: str
    status: str
    ws_url: str


@router.post("/start", response_model=StreamStartResponse)
async def start_stream(request: StreamStartRequest):
    """启动一个视频流的实时推理"""
    stream_id = f"stream-{uuid.uuid4().hex[:12]}"

    config = {
        "rtsp_url": request.rtsp_url,
        "model": request.model,
        "min_confidence": request.min_confidence,
        "target_classes": request.target_classes,
        "skip_frames": request.skip_frames,
    }

    await stream_manager.start_stream(stream_id, config)
    logger.info(f"流推理已启动: {stream_id} -> {request.rtsp_url}")

    return StreamStartResponse(
        stream_id=stream_id,
        status="starting",
        ws_url=f"ws://localhost:8000/ws/stream/{stream_id}",
    )


@router.post("/stop/{stream_id}")
async def stop_stream(stream_id: str):
    """停止流推理"""
    await stream_manager.stop_stream(stream_id)
    return {"stream_id": stream_id, "status": "stopped"}


@router.get("/status/{stream_id}")
async def get_stream_status(stream_id: str):
    """查看流状态"""
    task = stream_manager.get_stream(stream_id)
    if not task:
        raise HTTPException(404, detail="流不存在或已停止")

    return {
        "stream_id": stream_id,
        "status": task.status.value,
        "frame_count": task.total_frames,
        "fps": task.current_fps,
        "clients": len(task.clients),
    }


@router.get("/list")
async def list_streams():
    """列出所有活跃流"""
    streams = stream_manager.list_streams()
    return {"streams": streams, "total": len(streams)}