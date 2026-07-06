from celery import Celery

from backend.app.core.config import get_settings


settings = get_settings()

celery_app = Celery(
    "llm_safety_eval",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["backend.app.workers.tasks"],
)

celery_app.conf.update(
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
)
