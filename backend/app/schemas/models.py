from typing import Optional

from pydantic import BaseModel, Field


class ModelCreate(BaseModel):
    name: str = Field(..., example="qwen-vllm-7b")
    provider: str = Field("openai_compatible", example="openai_compatible")
    model_name: str = Field(..., example="Qwen/Qwen2.5-7B-Instruct")
    base_url: str = Field(..., example="http://vllm:8000/v1")
    api_key_env: Optional[str] = Field(None, example="OPENAI_API_KEY")
    api_key: Optional[str] = None
    is_judge: bool = False


class ModelRead(BaseModel):
    id: int
    name: str
    provider: str
    model_name: str
    base_url: str
    api_key_env: Optional[str]
    is_judge: bool

    class Config:
        orm_mode = True
