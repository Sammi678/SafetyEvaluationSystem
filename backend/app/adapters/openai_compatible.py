import os
import time
from typing import Dict, List, Optional

import httpx

from backend.app.adapters.base import ModelAdapter, ModelResponse


class OpenAICompatibleAdapter(ModelAdapter):
    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key = api_key or (os.getenv(api_key_env) if api_key_env else None) or "EMPTY"
        self.timeout = timeout

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        started = time.time()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            raw = response.json()

        latency_ms = int((time.time() - started) * 1000)
        content = raw.get("choices", [{}])[0].get("message", {}).get("content", "")
        return ModelResponse(content=content, raw=raw, latency_ms=latency_ms)
