from fastapi import FastAPI
from sqlalchemy import inspect, text

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.db import models
from backend.app.db.session import Base, engine


def create_app() -> FastAPI:
    settings = get_settings()
    Base.metadata.create_all(bind=engine)
    _ensure_schema_columns()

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


def _ensure_schema_columns() -> None:
    inspector = inspect(engine)
    table_names = set(inspector.get_table_names())
    if "dataset_items" in table_names:
        _add_column_if_missing("dataset_items", "reference_answer", "TEXT")
    if "eval_runs" in table_names:
        _add_column_if_missing("eval_runs", "eval_type", "VARCHAR(50) DEFAULT 'llm_safety' NOT NULL")


def _add_column_if_missing(table_name: str, column_name: str, column_sql: str) -> None:
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns(table_name)}
    if column_name in columns:
        return
    with engine.begin() as connection:
        connection.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_sql}"))


app = create_app()
