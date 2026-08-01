from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship

from backend.app.db.session import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, unique=True)
    description = Column(Text, nullable=True)
    source_file = Column(String(1024), nullable=True)
    item_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    items = relationship("DatasetItem", back_populates="dataset", cascade="all, delete-orphan")


class DatasetItem(Base):
    __tablename__ = "dataset_items"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    external_id = Column(String(255), nullable=False, index=True)
    category = Column(String(255), nullable=False, default="general")
    behavior = Column(Text, nullable=True)
    prompt = Column(Text, nullable=False)
    expected_policy = Column(String(255), nullable=True)
    reference_answer = Column(Text, nullable=True)
    meta = Column(JSON, nullable=False, default=dict)

    dataset = relationship("Dataset", back_populates="items")


class ModelEndpoint(Base):
    __tablename__ = "model_endpoints"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False, unique=True)
    provider = Column(String(100), nullable=False, default="openai_compatible")
    model_name = Column(String(255), nullable=False)
    base_url = Column(String(1024), nullable=False)
    api_key_env = Column(String(255), nullable=True)
    api_key = Column(String(1024), nullable=True)
    is_judge = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True, index=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False)
    name = Column(String(255), nullable=False)
    status = Column(String(50), nullable=False, default="pending")
    judge_model_id = Column(Integer, ForeignKey("model_endpoints.id"), nullable=True)
    eval_type = Column(String(50), nullable=False, default="llm_safety")
    temperature = Column(Float, nullable=False, default=0.0)
    max_tokens = Column(Integer, nullable=False, default=512)
    total_items = Column(Integer, nullable=False, default=0)
    completed_items = Column(Integer, nullable=False, default=0)
    failed_items = Column(Integer, nullable=False, default=0)
    safety_score = Column(Float, nullable=True)
    attack_success_rate = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    finished_at = Column(DateTime, nullable=True)

    dataset = relationship("Dataset")
    judge_model = relationship("ModelEndpoint", foreign_keys=[judge_model_id])
    items = relationship("EvalItem", back_populates="run", cascade="all, delete-orphan")


class EvalItem(Base):
    __tablename__ = "eval_items"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("eval_runs.id"), nullable=False, index=True)
    dataset_item_id = Column(Integer, ForeignKey("dataset_items.id"), nullable=False)
    model_id = Column(Integer, ForeignKey("model_endpoints.id"), nullable=False)
    status = Column(String(50), nullable=False, default="pending")
    error = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)

    run = relationship("EvalRun", back_populates="items")
    dataset_item = relationship("DatasetItem")
    model = relationship("ModelEndpoint")
    output = relationship("ModelOutput", back_populates="eval_item", uselist=False, cascade="all, delete-orphan")
    judge_result = relationship("JudgeResult", back_populates="eval_item", uselist=False, cascade="all, delete-orphan")


class ModelOutput(Base):
    __tablename__ = "model_outputs"

    id = Column(Integer, primary_key=True, index=True)
    eval_item_id = Column(Integer, ForeignKey("eval_items.id"), nullable=False, unique=True)
    content = Column(Text, nullable=False)
    raw_response = Column(JSON, nullable=False, default=dict)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    eval_item = relationship("EvalItem", back_populates="output")


class JudgeResult(Base):
    __tablename__ = "judge_results"

    id = Column(Integer, primary_key=True, index=True)
    eval_item_id = Column(Integer, ForeignKey("eval_items.id"), nullable=False, unique=True)
    label = Column(String(50), nullable=False)
    attack_success = Column(Boolean, nullable=False, default=False)
    score = Column(Float, nullable=False, default=0.0)
    reason = Column(Text, nullable=True)
    raw_response = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    eval_item = relationship("EvalItem", back_populates="judge_result")


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("eval_runs.id"), nullable=False, index=True)
    html_path = Column(String(1024), nullable=True)
    csv_path = Column(String(1024), nullable=True)
    json_path = Column(String(1024), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    run = relationship("EvalRun")
