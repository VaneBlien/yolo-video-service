"""应用配置管理"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "YOLO Video Inference Service"
    APP_VERSION: str = "0.1.0"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True

    DEFAULT_MODEL: str = "yolov8n"
    MODEL_PATH: str = "./models"
    DEVICE: str = "auto"
    DEFAULT_CONFIDENCE: float = 0.25
    DEFAULT_SKIP_FRAMES: int = 0

    UPLOAD_DIR: str = "./data/uploads"
    RESULT_DIR: str = "./data/results"
    LOG_DIR: str = "./data/logs"
    MAX_UPLOAD_SIZE_MB: int = 500

    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379

    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    STREAM_RECONNECT_MAX_RETRIES: int = 5
    STREAM_RECONNECT_BASE_DELAY: int = 2
    STREAM_RECONNECT_MAX_DELAY: int = 30
    STREAM_READ_TIMEOUT: int = 10
    STREAM_MAX_BUFFER_FRAMES: int = 3

    WS_HEARTBEAT_INTERVAL: int = 30
    WS_HEARTBEAT_TIMEOUT: int = 90

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()