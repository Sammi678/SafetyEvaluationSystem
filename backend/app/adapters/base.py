from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class ModelResponse:
    content: str
    raw: Dict[str, Any]
    latency_ms: int


class ModelAdapter:
    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse:
        raise NotImplementedError
