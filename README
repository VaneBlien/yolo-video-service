
# 🎯 YOLO Video Sequence Inference Service

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.2+-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

基于 YOLO 的视频序列目标检测与追踪推理服务，支持异步批量处理和实时流推送两种模式。

## ✨ 特性

- 🔍 **双模式推理** — 文件异步模式 + RTSP 实时流模式
- 🎥 **多格式支持** — MP4 / AVI / MOV 视频文件，RTSP / RTMP 视频流
- 🏷️ **目标追踪** — ByteTrack 集成，逐帧分配唯一 track_id
- 📡 **WebSocket 推送** — 检测结果实时推送到多个客户端
- 🔄 **断流重连** — 指数退避策略，自动恢复中断的流
- 🎛️ **灵活过滤** — 按类别、置信度动态订阅
- 🐳 **容器化部署** — Docker Compose 一键启动
- ⚡ **异步处理** — Celery + Redis 实现高并发任务队列

---

## 🚀 快速开始

### 环境要求

| 依赖 | 版本要求 |
|------|---------|
| Python | 3.10+ |
| Redis | 7.0+ |
| CUDA (可选) | 11.8+ |

### 本地开发

```bash
# 1. 克隆项目
git clone https://github.com/yourname/yolo-video-service.git
cd yolo-video-service

# 2. 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动 Redis
docker run -d --name redis -p 6379:6379 redis:7-alpine

# 5. 启动 FastAPI
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 6. 启动 Celery Worker（新终端）
celery -A app.tasks.celery_worker.celery_app worker --loglevel=info --pool=solo
```

访问 [http://localhost:8000/docs](http://localhost:8000/docs) 进入 Swagger API 文档。

### Docker 部署

```bash
# 构建并启动全部服务
docker-compose build
docker-compose up -d

# 查看日志
docker-compose logs -f fastapi
docker-compose logs -f celery

# 停止服务
docker-compose down
```

容器包含：
- **Nginx** — 反向代理，监听 80 端口
- **FastAPI** — API 服务
- **Celery Worker** — 异步任务处理
- **Redis** — 消息队列和缓存

---

## 📡 API 接口

| 方法 | 端点 | 说明 |
|------|------|------|
| `POST` | `/api/v1/video/detect/image` | 单张图片同步检测 |
| `POST` | `/api/v1/video/detect` | 提交视频文件异步推理 |
| `GET` | `/api/v1/video/result/{task_id}` | 查询推理结果 / 进度 |
| `POST` | `/api/v1/stream/start` | 启动视频流推理 |
| `POST` | `/api/v1/stream/stop/{id}` | 停止视频流 |
| `GET` | `/api/v1/stream/status/{id}` | 查看流状态 |
| `GET` | `/api/v1/stream/list` | 列出所有活跃流 |
| `WS` | `/ws/stream/{stream_id}` | WebSocket 实时推送 |
| `GET` | `/health` | 健康检查 |

---

## 🎮 使用示例

### 单图检测

```bash
curl -X POST http://localhost:8000/api/v1/video/detect/image \
  -F "file=@image.jpg" \
  -F "min_confidence=0.5" \
  -F "target_classes=person,car"
```

### 视频异步推理

```bash
# 1. 提交任务
curl -X POST http://localhost:8000/api/v1/video/detect \
  -F "file=@video.mp4" \
  -F "skip_frames=2"

# 响应: {"task_id": "xxx-xxx", "status": "processing"}

# 2. 轮询结果
curl http://localhost:8000/api/v1/video/result/xxx-xxx
```

### 实时流推理

```bash
# 1. 启动流
curl -X POST http://localhost:8000/api/v1/stream/start \
  -H "Content-Type: application/json" \
  -d '{
    "rtsp_url": "rtsp://192.168.1.100:554/stream1",
    "min_confidence": 0.5,
    "target_classes": ["person", "car"],
    "skip_frames": 2
  }'

# 响应: {"stream_id": "stream-xxx", "ws_url": "ws://..."}

# 2. 连接 WebSocket 接收实时结果
# 用 wscat、Postman 或浏览器连接 ws_url
```

---

## 🏗️ 项目结构

```
yolo-video-service/
├── app/
│   ├── api/                # REST + WebSocket 接口层
│   │   ├── video.py        # 文件推理接口
│   │   ├── stream.py       # 流管理接口
│   │   └── websocket.py    # WebSocket 端点
│   ├── inference/          # 推理引擎层
│   │   └── engine.py       # YOLO 模型单例
│   ├── stream/             # 流管理层
│   │   ├── manager.py      # 流生命周期管理
│   │   └── reconnect.py    # 断流重连状态机
│   ├── tracking/           # 目标追踪层
│   │   └── tracker.py      # ByteTrack 封装
│   ├── tasks/              # 异步任务层
│   │   └── celery_worker.py
│   ├── utils/              # 工具层
│   │   └── logger.py
│   ├── config.py           # 配置管理
│   └── main.py             # FastAPI 入口
├── docker/                 # Docker 配置
│   ├── Dockerfile.fastapi
│   ├── Dockerfile.celery
│   └── nginx.conf
├── models/                 # 模型存储
├── data/                   # 持久化存储
│   ├── uploads/
│   ├── results/
│   └── logs/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🔧 配置说明

配置文件 `.env` 中的关键参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `DEFAULT_MODEL` | `yolov8n` | 默认模型名称 |
| `DEVICE` | `auto` | 推理设备 (auto/cuda/cpu) |
| `DEFAULT_CONFIDENCE` | `0.25` | 默认置信度阈值 |
| `STREAM_RECONNECT_MAX_RETRIES` | `5` | 流最大重连次数 |
| `STREAM_READ_TIMEOUT` | `10` | 流读取超时（秒） |
| `MAX_UPLOAD_SIZE_MB` | `500` | 最大上传文件大小 |

---

## 📊 性能参考

| 模型 | 单帧推理 | 25fps 流 (跳帧3) | 建议最大并发流 |
|------|---------|-------------------|---------------|
| YOLOv8n | ~10ms | 8.3 帧/秒 | ~8 路 |
| YOLOv8s | ~20ms | ~6 帧/秒 | ~4 路 |
| YOLOv8m | ~40ms | ~4 帧/秒 | ~2 路 |

> 测试环境：NVIDIA T4，GPU 推理

---

## 📝 WebSocket 消息格式

### 检测结果（高频）

```json
{
  "type": "detection",
  "stream_id": "stream-xxx",
  "frame_id": 1523,
  "timestamp": 1704326400.123,
  "fps": 25.0,
  "detections": [
    {
      "class": "person",
      "confidence": 0.92,
      "track_id": 5,
      "box": {"x1": 120, "y1": 340, "x2": 280, "y2": 560}
    }
  ]
}
```

### 流状态通知（低频）

```json
{
  "type": "status",
  "stream_id": "stream-xxx",
  "event": "stream_connected",
  "message": "视频流连接成功",
  "timestamp": 1704326400.0
}
```

---

## 🛣️ 路线图

- [x] 单图推理 API
- [x] 视频文件异步推理
- [x] RTSP 流实时推理
- [x] WebSocket 实时推送
- [x] 断流自动重连
- [x] ByteTrack 目标追踪
- [x] Docker 容器化部署
- [ ] 标注视频生成
- [ ] 前端可视化面板
- [ ] 多 GPU 并行推理
- [ ] Prometheus 监控集成

---

## 🤝 贡献

欢迎提 Issue 和 PR！

## 📄 许可

[MIT License](LICENSE)
```

