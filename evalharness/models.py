from datetime import datetime, timezone

from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey, JSON
from sqlalchemy.orm import relationship

from .database import Base


def utcnow():
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(Integer, primary_key=True)
    name = Column(String(255), unique=True, nullable=False, index=True)
    version = Column(String(64), default="1")
    tags = Column(String(255), default="")
    created_at = Column(DateTime, default=utcnow)

    items = relationship("DatasetItem", back_populates="dataset", cascade="all, delete-orphan")


class DatasetItem(Base):
    __tablename__ = "dataset_items"

    id = Column(Integer, primary_key=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id"), nullable=False, index=True)
    prompt = Column(Text, nullable=False)
    expected = Column(Text, default="")
    tags = Column(String(255), default="")

    dataset = relationship("Dataset", back_populates="items")


class Run(Base):
    __tablename__ = "runs"

    id = Column(Integer, primary_key=True)
    dataset_name = Column(String(255), nullable=False, index=True)
    model = Column(String(255), nullable=False)
    scorers = Column(String(500), default="")
    started_at = Column(DateTime, default=utcnow)
    finished_at = Column(DateTime, nullable=True)
    status = Column(String(32), default="running")

    results = relationship("Result", back_populates="run", cascade="all, delete-orphan")


class Result(Base):
    __tablename__ = "results"

    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"), nullable=False, index=True)
    item_id = Column(Integer, ForeignKey("dataset_items.id"), nullable=False)
    prompt = Column(Text, nullable=False)
    expected = Column(Text, default="")
    output = Column(Text, default="")
    scores = Column(JSON, default=dict)  # {scorer_name: {score, passed, reason}}
    aggregate_score = Column(Float, default=0.0)
    passed = Column(Integer, default=0)
    latency_ms = Column(Float, default=0.0)
    prompt_tokens = Column(Integer, default=0)
    completion_tokens = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    cached = Column(Integer, default=0)
    error = Column(Text, default="")

    run = relationship("Run", back_populates="results")
