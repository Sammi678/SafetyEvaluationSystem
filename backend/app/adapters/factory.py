from backend.app.adapters.base import ModelAdapter
from backend.app.adapters.openai_compatible import OpenAICompatibleAdapter
from backend.app.db.models import ModelEndpoint


def build_adapter(model: ModelEndpoint) -> ModelAdapter:
    if model.provider in {"openai_compatible", "vllm", "openai", "deepseek", "dashscope"}:
        return OpenAICompatibleAdapter(
            base_url=model.base_url,
            model_name=model.model_name,
            api_key=model.api_key,
            api_key_env=model.api_key_env,
        )
    raise ValueError(f"Unsupported model provider: {model.provider}")
