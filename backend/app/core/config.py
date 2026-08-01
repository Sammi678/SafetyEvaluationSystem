from functools import lru_cache
from pydantic import BaseSettings


class Settings(BaseSettings):
    app_name: str = "LLM Safety Eval Platform"
    database_url: str = "sqlite:///./llm_eval.db"
    redis_url: str = "redis://localhost:6379/0"
    report_dir: str = "./reports"
    dataset_dir: str = "./datasets"
    embedding_model_name: str = "BAAI/bge-small-zh-v1.5"
    embedding_local_files_only: bool = False

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
