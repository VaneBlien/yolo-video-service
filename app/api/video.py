"""视频文件推理相关接口"""
import uuid
import json
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from typing import Optional
import cv2
import numpy as np
from celery.result import AsyncResult
from app.config import settings
from app.utils.logger import logger

router = APIRouter()


# ==================== 单图推理 ====================

@router.post("/detect/image")
async def detect_single_image(
    file: UploadFile = File(..., description="图片文件"),
    min_confidence: float = Form(0.25, ge=0.0, le=1.0),
    target_classes: Optional[str] = Form(None, description="目标类别，逗号分隔"),
):
    """单张图片目标检测（同步，立即返回）"""
    from app.inference.engine import get_engine

    allowed = ["image/jpeg", "image/png", "image/bmp", "image/webp"]
    if file.content_type not in allowed:
        raise HTTPException(400, detail=f"不支持的图片格式: {file.content_type}")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, detail="无法解码图片")

    target_list = None
    if target_classes:
        target_list = [c.strip() for c in target_classes.split(",") if c.strip()]

    engine = get_engine()
    detections = engine.infer(frame, min_confidence=min_confidence, target_classes=target_list)

    class_counts = {}
    for d in detections:
        class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1

    return {
        "detections": detections,
        "count": len(detections),
        "summary": class_counts,
        "image_size": {"width": frame.shape[1], "height": frame.shape[0]},
    }


# ==================== 视频异步推理 ====================

@router.post("/detect")
async def submit_video_detection(
    file: UploadFile = File(..., description="视频文件"),
    model: str = Form("yolov8n"),
    skip_frames: int = Form(0, description="跳帧间隔，0=不跳帧"),
    min_confidence: float = Form(0.25, ge=0.0, le=1.0),
    target_classes: Optional[str] = Form(None, description="目标类别，逗号分隔"),
    draw_boxes: bool = Form(False, description="是否生成标注视频（暂未实现）"),
):
    """
    提交视频异步推理任务
    支持: MP4, AVI, MOV
    返回 task_id，通过 GET /api/v1/video/result/{task_id} 轮询结果
    """
    # 校验格式
    allowed_types = ["video/mp4", "video/x-msvideo", "video/quicktime"]
    if file.content_type not in allowed_types:
        raise HTTPException(400, detail=f"不支持的文件格式: {file.content_type}，仅支持 MP4/AVI/MOV")

    # 生成任务ID
    task_id = str(uuid.uuid4())

    # 保存上传文件
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_ext = Path(file.filename).suffix or ".mp4"
    saved_path = upload_dir / f"{task_id}{file_ext}"

    contents = await file.read()
    with open(saved_path, "wb") as f:
        f.write(contents)

    logger.info(f"文件已保存: {saved_path} ({len(contents)} bytes)")

    # 解析目标类别
    target_list = None
    if target_classes:
        target_list = [c.strip() for c in target_classes.split(",") if c.strip()]

    # 发送 Celery 任务
    from app.tasks.celery_worker import video_detect_task

    task_config = {
        "model": model,
        "skip_frames": skip_frames,
        "min_confidence": min_confidence,
        "target_classes": target_list,
        "draw_boxes": draw_boxes,
    }

    celery_task = video_detect_task.delay(task_id, str(saved_path), task_config)

    logger.info(f"Celery任务已发送: task_id={task_id}, celery_id={celery_task.id}")

    return JSONResponse(
        status_code=202,
        content={
            "task_id": task_id,
            "celery_id": celery_task.id,
            "status": "processing",
            "message": "任务已提交",
        },
    )


@router.get("/result/{task_id}")
async def get_detection_result(task_id: str):
    """
    查询推理任务结果
    状态: processing → completed / failed
    processing 时返回进度百分比
    """
    from app.tasks.celery_worker import video_detect_task

    # 先检查是否已保存到文件（任务完成后）
    result_file = Path(settings.RESULT_DIR) / f"{task_id}.json"
    if result_file.exists():
        with open(result_file, "r", encoding="utf-8") as f:
            return json.load(f)

    # 尝试通过 Celery 查询状态（用 task_id 反查）
    # 注意：Celery 的 task_id 和我们的 task_id 不同，这里做简化处理
    # 实际中可以通过 Redis 存映射关系，目前先返回通用状态
    return {
        "task_id": task_id,
        "status": "processing",
        "message": "任务处理中，请稍后重试",
    }