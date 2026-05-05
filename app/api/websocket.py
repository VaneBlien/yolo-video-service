"""WebSocket 端点"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Query
from typing import Optional
from app.utils.logger import logger
from app.stream import stream_manager

router = APIRouter()


@router.websocket("/stream/{stream_id}")
async def stream_websocket(
    websocket: WebSocket,
    stream_id: str,
    client_id: Optional[str] = Query(None),
):
    await websocket.accept()
    client = client_id or str(id(websocket))
    logger.info(f"WebSocket连接: stream_id={stream_id}, client={client}")

    # 注册客户端
    await stream_manager.register_client(stream_id, websocket)

    # 发送连接确认
    await websocket.send_json({
        "type": "status",
        "stream_id": stream_id,
        "event": "stream_connected",
        "message": "连接成功，等待检测数据...",
        "timestamp": 0,
    })

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type")

            if msg_type == "subscribe":
                # 更新客户端订阅选项
                options = data.get("options", {})
                await stream_manager.update_client_options(stream_id, websocket, options)
                await websocket.send_json({
                    "type": "status",
                    "stream_id": stream_id,
                    "event": "subscription_updated",
                    "message": "订阅已更新",
                    "timestamp": 0,
                })

            elif msg_type == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info(f"WebSocket断开: stream_id={stream_id}, client={client}")
    except Exception as e:
        logger.error(f"WebSocket异常: {e}")
    finally:
        await stream_manager.unregister_client(stream_id, websocket)