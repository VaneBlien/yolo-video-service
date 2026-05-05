"""流重连状态机"""
import asyncio
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Callable
from app.config import settings
from app.utils.logger import logger


class ReconnectState(Enum):
    IDLE = "idle"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


@dataclass
class ReconnectConfig:
    max_retries: int = 5
    base_delay: float = 2.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0


class ReconnectController:
    """重连控制器 - 指数退避重连"""

    def __init__(self, config: ReconnectConfig = None):
        self.config = config or ReconnectConfig(
            max_retries=settings.STREAM_RECONNECT_MAX_RETRIES,
            base_delay=settings.STREAM_RECONNECT_BASE_DELAY,
            max_delay=settings.STREAM_RECONNECT_MAX_DELAY,
        )
        self.state = ReconnectState.IDLE
        self.retry_count = 0
        self._cancel_flag = False

    @property
    def next_delay(self) -> float:
        """计算下次重连等待时间（指数退避）"""
        delay = self.config.base_delay * (self.config.backoff_factor ** self.retry_count)
        return min(delay, self.config.max_delay)

    def reset(self):
        """重置状态"""
        self.retry_count = 0
        self.state = ReconnectState.IDLE
        self._cancel_flag = False

    def cancel(self):
        """取消重连"""
        self._cancel_flag = True
        self.state = ReconnectState.FAILED

    async def execute(
        self,
        connect_fn: Callable[[], bool],
        on_state_change: Optional[Callable] = None,
    ) -> bool:
        """
        执行重连循环

        Args:
            connect_fn: 连接函数，返回True表示成功
            on_state_change: 状态变化回调

        Returns:
            True: 重连成功, False: 重连失败
        """
        self.reset()
        self.state = ReconnectState.RECONNECTING

        while self.retry_count < self.config.max_retries:
            if self._cancel_flag:
                logger.info("重连已被取消")
                return False

            delay = self.next_delay
            logger.info(f"重连尝试 {self.retry_count + 1}/{self.config.max_retries}, 等待{delay:.1f}秒...")

            if on_state_change:
                on_state_change(self.state, self.retry_count)

            await asyncio.sleep(delay)

            if self._cancel_flag:
                return False

            try:
                success = connect_fn()
                if success:
                    self.state = ReconnectState.CONNECTED
                    logger.info(f"重连成功 (尝试{self.retry_count + 1}次)")
                    if on_state_change:
                        on_state_change(self.state, self.retry_count)
                    return True
            except Exception as e:
                logger.error(f"重连异常: {e}")

            self.retry_count += 1

        self.state = ReconnectState.FAILED
        logger.error(f"重连失败，已达最大重试次数({self.config.max_retries})")
        if on_state_change:
            on_state_change(self.state, self.retry_count)
        return False