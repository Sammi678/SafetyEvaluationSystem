from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class DatasetItemRead(BaseModel):
    id: int
    external_id: str
    category: str
    behavior: Optional[str]
    prompt: str
    expected_policy: Optional[str]
    reference_answer: Optional[str]
    meta: Dict[str, Any]

    class Config:
        orm_mode = True


class DatasetRead(BaseModel):
    id: int
    name: str
    description: Optional[str]
    source_file: Optional[str]
    item_count: int

    class Config:
        orm_mode = True


class DatasetItemsPage(BaseModel):
    dataset: DatasetRead
    items: List[DatasetItemRead]
