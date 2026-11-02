"""SQLAlchemy models for documents with vector and full-text search columns."""
from datetime import datetime
from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, DateTime, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from service.app.config import settings
from service.app.database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(String(255), primary_key=True, index=True)
    title = Column(Text, nullable=True)
    text = Column(Text, nullable=False)
    embedding = Column(Vector(settings.embedding_dim), nullable=False)
    metadata_ = Column("metadata", JSONB, default=dict)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
