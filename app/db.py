"""SQLAlchemy-модели и подключение к PostgreSQL + pgvector."""
from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from app.config import get_settings

EMBEDDING_DIM = 384  # paraphrase-multilingual-MiniLM-L12-v2


class Base(DeclarativeBase):
    pass


class Vacancy(Base):
    __tablename__ = "vacancies"

    id: Mapped[str] = mapped_column(String, primary_key=True)  # hh.ru vacancy id
    title: Mapped[str] = mapped_column(String)
    url: Mapped[str] = mapped_column(String)
    employer: Mapped[str] = mapped_column(String, default="не указан")
    address: Mapped[str] = mapped_column(String, default="")
    salary_text: Mapped[str] = mapped_column(String, default="не указана")
    salary_from: Mapped[int | None] = mapped_column(Integer, nullable=True)
    salary_to: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(String, nullable=True)
    is_remote: Mapped[bool] = mapped_column(Boolean, default=False)
    experience: Mapped[str] = mapped_column(String, default="")
    employment: Mapped[str] = mapped_column(String, default="")
    key_skills: Mapped[str] = mapped_column(Text, default="")  # через запятую
    description_raw: Mapped[str] = mapped_column(Text, default="")
    collected_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    chunks: Mapped[list["Chunk"]] = relationship(back_populates="vacancy", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    vacancy_id: Mapped[str] = mapped_column(ForeignKey("vacancies.id", ondelete="CASCADE"))
    section: Mapped[str] = mapped_column(String)  # responsibilities/requirements/conditions/other
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))

    vacancy: Mapped[Vacancy] = relationship(back_populates="chunks")


def get_engine():
    settings = get_settings()
    return create_engine(settings.database_url)


def get_session_factory():
    return sessionmaker(bind=get_engine())


def init_db() -> None:
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_search"))
        conn.commit()
    Base.metadata.create_all(engine)
    with engine.connect() as conn:
        # BM25-индекс (pg_search) на chunks.text — используется bm25_search()
        # в app/rag/bm25.py. Обновляется автоматически при вставке/удалении строк.
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS chunks_bm25_idx ON chunks "
                "USING bm25 (id, text) WITH (key_field='id')"
            )
        )
        conn.commit()
