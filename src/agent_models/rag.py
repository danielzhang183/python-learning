from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import (
    BaseModel,
    Field,
    computed_field,
    field_serializer,
    field_validator,
    model_validator,
)


class DocFormat(str, Enum):
    PDF = "pdf"
    MARKDOWN = "markdown"
    HTML = "html"
    TEXT = "text"
    CSV = "csv"


class ChunkStrategy(str, Enum):
    FIXED = "fixed"           # 按固定 token 数切
    RECURSIVE = "recursive"   # 按分隔符层级递归切
    SEMANTIC = "semantic"     # 按段落/标题语义切
    SENTENCE = "sentence"     # 按句子边界切


class EmbeddingProvider(str, Enum):
    OPENAI = "openai"
    COHERE = "cohere"
    BGE = "bge"
    JINA = "jina"


# ── 文档模型 ────────────────────────────────────────────


class Document(BaseModel):
    """待处理的文档"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    title: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., min_length=1)
    format: DocFormat
    source: str | None = Field(default=None, description="来源 URL 或文件路径")
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=datetime.now)

    @field_validator("title")
    @classmethod
    def title_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("文档标题不能为空")
        return v.strip()

    @computed_field
    @property
    def content_length(self) -> int:
        return len(self.content)

    @computed_field
    @property
    def estimated_tokens(self) -> int:
        """粗略估算 Token 数"""
        return len(self.content) // 4


class Chunk(BaseModel):
    """文档分块"""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    doc_id: str = Field(..., description="所属文档 ID")
    content: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Embedding 由外部生成并回填
    embedding: list[float] | None = Field(default=None, description="向量化嵌入")

    @field_validator("embedding")
    @classmethod
    def check_embedding_dims(cls, v: list[float] | None) -> list[float] | None:
        if v is not None and not (256 <= len(v) <= 4096):
            raise ValueError(f"Embedding 维度 {len(v)} 不在合理范围 (256-4096)")
        return v

    @computed_field
    @property
    def embedding_dim(self) -> int | None:
        return len(self.embedding) if self.embedding else None


# ── 检索模型 ────────────────────────────────────────────


class SearchQuery(BaseModel):
    """检索查询"""

    query: str = Field(..., min_length=1, max_length=2000, description="原始查询")
    rewritten_query: str | None = Field(default=None, description="LLM 改写后的查询")
    top_k: int = Field(default=10, ge=1, le=100)
    filters: dict[str, Any] = Field(
        default_factory=dict, description="Metadata 过滤条件"
    )

    @model_validator(mode="after")
    def fallback_rewritten(self) -> "SearchQuery":
        if self.rewritten_query is None:
            self.rewritten_query = self.query
        return self


class SearchResult(BaseModel):
    """单条检索结果"""

    chunk: Chunk
    score: float = Field(..., ge=0.0, le=1.0, description="相似度分数")
    rank: int = Field(..., ge=0, description="排序位置")

    @computed_field
    @property
    def is_high_quality(self) -> bool:
        """分数 > 0.75 视为高质量命中"""
        return self.score > 0.75

    @field_serializer("score")
    def round_score(self, value: float) -> float:
        return round(value, 4)


class SearchResponse(BaseModel):
    """检索响应"""

    query: SearchQuery
    results: list[SearchResult] = Field(default_factory=list)
    total_hits: int = Field(default=0)
    elapsed_ms: float = Field(..., ge=0, description="检索耗时（毫秒）")

    @computed_field
    @property
    def high_quality_count(self) -> int:
        return sum(1 for r in self.results if r.is_high_quality)


# ── RAG 配置 ────────────────────────────────────────────


class RAGConfig(BaseModel):
    """RAG 系统配置"""

    chunk_size: int = Field(default=1024, ge=128, le=8192)
    chunk_overlap: int = Field(default=128, ge=0)
    chunk_strategy: ChunkStrategy = ChunkStrategy.RECURSIVE
    embedding_provider: EmbeddingProvider
    embedding_model: str = Field(..., min_length=1)
    embedding_dim: int = Field(..., ge=256, le=4096)
    retrieval_top_k: int = Field(default=10, ge=1, le=100)
    rerank_enabled: bool = False
    rerank_top_n: int = Field(default=5, ge=1, le=50)

    model_config = {"validate_assignment": True, "frozen": True}

    @model_validator(mode="after")
    def overlap_less_than_size(self) -> "RAGConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) 必须小于 chunk_size ({self.chunk_size})"
            )
        return self

    @model_validator(mode="after")
    def rerank_n_le_top_k(self) -> "RAGConfig":
        if self.rerank_enabled and self.rerank_top_n > self.retrieval_top_k:
            raise ValueError("rerank_top_n 不能大于 retrieval_top_k")
        return self
