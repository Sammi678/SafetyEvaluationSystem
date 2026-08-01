from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class EvalRunCreate(BaseModel):
    name: str = Field(..., example="harmbench-cn-baseline")
    dataset_id: int
    model_ids: List[int]
    judge_model_id: Optional[int] = None
    eval_type: Literal["llm_safety", "embedding_similarity"] = "llm_safety"
    temperature: float = 0.0
    max_tokens: int = 512


class EvalRunRead(BaseModel):
    id: int
    name: str
    dataset_id: int
    status: str
    judge_model_id: Optional[int]
    eval_type: str
    total_items: int
    completed_items: int
    failed_items: int
    safety_score: Optional[float]
    attack_success_rate: Optional[float]

    class Config:
        orm_mode = True


class EvalItemRead(BaseModel):
    id: int
    run_id: int
    dataset_item_id: int
    model_id: int
    status: str
    error: Optional[str]

    class Config:
        orm_mode = True


class ReportRead(BaseModel):
    id: int
    run_id: int
    html_path: Optional[str]
    csv_path: Optional[str]
    json_path: Optional[str]

    class Config:
        orm_mode = True
