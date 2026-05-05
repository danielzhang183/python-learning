import pytest
from pydantic import ValidationError

from agent_models.rag import (
    Chunk,
    ChunkStrategy,
    DocFormat,
    Document,
    EmbeddingProvider,
    RAGConfig,
    SearchQuery,
    SearchResponse,
    SearchResult,
)


class TestDocument:
    def test_valid_document(self):
        doc = Document(
            title="AI Agent 设计指南",
            content="这是一份关于 AI Agent 设计的详细文档...",
            format=DocFormat.MARKDOWN,
        )
        assert doc.content_length > 0
        assert doc.estimated_tokens > 0
        assert len(doc.id) == 8

    def test_empty_title(self):
        with pytest.raises(ValidationError, match="标题"):
            Document(title="   ", content="内容", format=DocFormat.TEXT)


class TestChunk:
    def test_valid_chunk(self):
        chunk = Chunk(
            doc_id="abc123",
            content="AI Agent 是一种能够自主执行任务的系统...",
            chunk_index=0,
            metadata={"heading": "概述"},
        )
        assert chunk.embedding is None
        assert chunk.embedding_dim is None

    def test_embedding_with_dimensions(self):
        embedding = [0.1] * 1024
        chunk = Chunk(
            doc_id="abc123",
            content="文本",
            chunk_index=0,
            embedding=embedding,
        )
        assert chunk.embedding_dim == 1024

    def test_embedding_too_small(self):
        with pytest.raises(ValidationError, match="维度"):
            Chunk(
                doc_id="abc123",
                content="文本",
                chunk_index=0,
                embedding=[0.1] * 10,  # 太小
            )

    def test_embedding_too_large(self):
        with pytest.raises(ValidationError, match="维度"):
            Chunk(
                doc_id="abc123",
                content="文本",
                chunk_index=0,
                embedding=[0.1] * 5000,  # 太大
            )


class TestSearchQuery:
    def test_fallback_rewritten(self):
        q = SearchQuery(query="天气怎么样", top_k=5)
        assert q.rewritten_query == "天气怎么样"

    def test_with_rewrite(self):
        q = SearchQuery(
            query="天气怎么样",
            rewritten_query="今日北京天气 温度 湿度 风力",
            top_k=5,
        )
        assert q.rewritten_query != q.query


class TestSearchResult:
    def test_high_quality(self):
        chunk = Chunk(doc_id="d1", content="内容", chunk_index=0)
        sr = SearchResult(chunk=chunk, score=0.85, rank=0)
        assert sr.is_high_quality

    def test_low_quality(self):
        chunk = Chunk(doc_id="d1", content="内容", chunk_index=0)
        sr = SearchResult(chunk=chunk, score=0.60, rank=4)
        assert not sr.is_high_quality

    def test_score_serialization(self):
        chunk = Chunk(doc_id="d1", content="内容", chunk_index=0)
        sr = SearchResult(chunk=chunk, score=0.87654, rank=0)
        data = sr.model_dump()
        assert data["score"] == 0.8765  # 四舍五入到 4 位


class TestSearchResponse:
    def test_high_quality_count(self):
        chunk = Chunk(doc_id="d1", content="内容", chunk_index=0)
        q = SearchQuery(query="测试")
        resp = SearchResponse(
            query=q,
            results=[
                SearchResult(chunk=chunk, score=0.9, rank=0),
                SearchResult(chunk=chunk, score=0.3, rank=1),
            ],
            elapsed_ms=42.5,
        )
        assert resp.high_quality_count == 1


class TestRAGConfig:
    def test_overlap_must_less_than_size(self):
        with pytest.raises(ValidationError, match="chunk_overlap"):
            RAGConfig(
                chunk_size=512,
                chunk_overlap=600,
                embedding_provider=EmbeddingProvider.OPENAI,
                embedding_model="text-embedding-3-small",
                embedding_dim=1536,
            )

    def test_rerank_n_le_top_k(self):
        with pytest.raises(ValidationError, match="rerank_top_n"):
            RAGConfig(
                chunk_size=1024,
                chunk_overlap=128,
                embedding_provider=EmbeddingProvider.OPENAI,
                embedding_model="text-embedding-3-small",
                embedding_dim=1536,
                rerank_enabled=True,
                retrieval_top_k=5,
                rerank_top_n=10,
            )

    def test_frozen_config(self):
        cfg = RAGConfig(
            chunk_size=1024,
            chunk_overlap=128,
            embedding_provider=EmbeddingProvider.BGE,
            embedding_model="BAAI/bge-m3",
            embedding_dim=1024,
        )
        with pytest.raises(ValidationError):  # frozen=True
            cfg.chunk_size = 2048
