from fastapi import FastAPI

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.db import models
from backend.app.db.session import Base, engine


def create_app() -> FastAPI:
    settings = get_settings()
    Base.metadata.create_all(bind=engine)

    app = FastAPI(title=settings.app_name)
    app.include_router(router, prefix="/api")

    @app.get("/")
    def root():
        return {
            "name": settings.app_name,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
