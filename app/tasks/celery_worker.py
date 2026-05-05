"""Celery任务定义 - 视频文件异步推理"""
import json
import time
from pathlib import Path
from celery import Celery
from app.config import settings
from app.utils.logger import logger

celery_app = Celery(
    "yolo_video_tasks",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)


@celery_app.task(bind=True, name="video_detect")
def video_detect_task(self, task_id: str, file_path: str, config: dict):
    """
    视频文件异步推理任务

    config 字段:
        - model: 模型名称
        - skip_frames: 跳帧间隔
        - min_confidence: 最低置信度
        - target_classes: 目标类别列表
        - draw_boxes: 是否生成标注视频
    """
    import cv2
    from app.inference.engine import get_engine

    logger.info(f"[{task_id}] 开始视频推理: {file_path}")

    # 打开视频
    cap = cv2.VideoCapture(file_path)
    if not cap.isOpened():
        logger.error(f"[{task_id}] 无法打开视频文件: {file_path}")
        return {"task_id": task_id, "status": "failed", "error": "无法打开视频文件"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(f"[{task_id}] 视频信息: {total_frames}帧, {fps:.1f}fps, {width}x{height}")

    # 推理配置
    skip_frames = config.get("skip_frames", 0)
    min_confidence = config.get("min_confidence", 0.25)
    target_classes = config.get("target_classes") or None

    # 加载模型
    engine = get_engine(config.get("model"))

    # 结果存储
    all_detections = []
    class_counts = {}

    frame_idx = 0
    processed = 0
    start_time = time.time()

    # 逐帧读取并推理
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 跳帧
        if skip_frames > 0 and frame_idx % (skip_frames + 1) != 0:
            frame_idx += 1
            continue

        # 推理
        detections = engine.infer(frame, min_confidence=min_confidence, target_classes=target_classes)

        if detections:
            all_detections.append({
                "frame_id": frame_idx,
                "timestamp": round(frame_idx / fps, 2) if fps > 0 else 0,
                "objects": detections,
            })
            for d in detections:
                class_counts[d["class"]] = class_counts.get(d["class"], 0) + 1

        processed += 1
        frame_idx += 1

        # 每处理 5% 更新一次进度
        if total_frames > 0 and frame_idx % max(1, total_frames // 20) == 0:
            progress = int(frame_idx / total_frames * 100)
            elapsed = time.time() - start_time
            current_fps = processed / elapsed if elapsed > 0 else 0
            self.update_state(
                state="PROCESSING",
                meta={
                    "progress": progress,
                    "processed_frames": frame_idx,
                    "total_frames": total_frames,
                    "current_fps": round(current_fps, 1),
                },
            )
            logger.info(f"[{task_id}] 进度: {progress}% ({frame_idx}/{total_frames}), {current_fps:.1f}fps")

    cap.release()
    elapsed_total = time.time() - start_time

    # 汇总结果
    result = {
        "task_id": task_id,
        "status": "completed",
        "total_frames": total_frames,
        "processed_frames": processed,
        "fps": round(fps, 1),
        "duration_seconds": round(elapsed_total, 1),
        "processing_fps": round(processed / elapsed_total, 1) if elapsed_total > 0 else 0,
        "resolution": f"{width}x{height}",
        "detections": all_detections,
        "summary": {
            "total_objects": sum(class_counts.values()),
            "class_counts": class_counts,
        },
    }

    # 保存结果到文件
    result_dir = Path(settings.RESULT_DIR)
    result_dir.mkdir(parents=True, exist_ok=True)
    result_file = result_dir / f"{task_id}.json"
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"[{task_id}] 推理完成: {sum(class_counts.values())}个目标, 耗时{elapsed_total:.1f}s")
    return result