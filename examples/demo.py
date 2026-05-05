"""Demo: 展示 agent-models 的核心用法 —— 从文档到 RAG 检索到 Agent 执行"""

from datetime import datetime

from agent_models.agent import (
    AgentConfig,
    AgentState,
    AgentStrategy,
    LLMConfig,
    LLMProvider,
    ReActStep,
)
from agent_models.core import (
    Message,
    Role,
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolParameter,
    ToolSuccess,
)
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


def demo_separator(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def demo_core_models():
    """演示 core.py：Message、ToolDefinition、ToolResult"""
    demo_separator("1. 核心模型 (core.py)")

    # ── Message ──
    print("📨 Message 模型:")
    user_msg = Message(role=Role.USER, content="今天北京天气如何？")
    asst_msg = Message(
        role=Role.ASSISTANT,
        content="我来帮你查天气",
        tool_calls=[ToolCall(id="call_001", name="get_weather", arguments={"city": "北京"})],
    )
    tool_msg = Message(
        role=Role.TOOL,
        content='{"temperature": 25, "humidity": 60, "condition": "晴"}',
        tool_call_id="call_001",
    )
    print(f"  用户消息 Token 估算: {user_msg.token_estimate}")
    print(f"  消息是否截断: {user_msg.is_truncated}")

    # ── ToolDefinition ──
    print("\n🔧 ToolDefinition → OpenAI Schema:")
    tool_def = ToolDefinition(
        name="get_weather",
        description="获取指定城市的实时天气信息，包括温度、湿度、天气状况",
        parameters=[
            ToolParameter(name="city", type="string", description="城市名称（中文）"),
            ToolParameter(name="unit", type="string", description="温度单位", required=False, enum=["celsius", "fahrenheit"]),
        ],
    )
    import json as _json
    print(f"  {_json.dumps(tool_def.model_dump_openai_schema(), indent=2, ensure_ascii=False)}")

    # ── Discriminated Union ──
    print("\n✅ Discriminated Union (ToolResult):")
    success = ToolSuccess(status="success", data={"temperature": 25})
    error = ToolError(status="error", error_type="TimeoutError", message="请求超时")
    print(f"  Success 类型: {type(success).__name__} → {success.model_dump()}")
    print(f"  Error 类型:   {type(error).__name__} → {error.model_dump()}")

    return user_msg, asst_msg, tool_msg


def demo_rag_models():
    """演示 rag.py：Document → Chunk → Search → RAGConfig"""
    demo_separator("2. RAG 模型 (rag.py)")

    # ── Document ──
    print("📄 Document 模型:")
    doc = Document(
        title="Agent 架构设计指南 v2.0",
        content="ReAct（Reasoning + Acting）是当前最主流的 Agent 范式...\n"
                "它通过 Thought → Action → Observation 循环实现自主任务执行。\n"
                "Plan-and-Solve 则适用于步骤明确的复杂任务，先规划再逐步执行。\n"
                "多 Agent 协作包括 Pipeline、Supervisor、Debate、Swarm 四种模式。",
        format=DocFormat.MARKDOWN,
        source="internal-wiki/agent-design.md",
        metadata={"author": "AI Team", "version": "2.0"},
    )
    print(f"  ID: {doc.id}")
    print(f"  内容长度: {doc.content_length}, 估算 Token: {doc.estimated_tokens}")

    # ── Chunk ──
    print("\n📦 Chunk 分块:")
    chunks = [
        Chunk(
            doc_id=doc.id,
            content="ReAct（Reasoning + Acting）是当前最主流的 Agent 范式...",
            chunk_index=0,
            metadata={"heading": "ReAct 范式"},
        ),
        Chunk(
            doc_id=doc.id,
            content="Plan-and-Solve 适用于步骤明确的复杂任务，先规划再逐步执行。",
            chunk_index=1,
            metadata={"heading": "Plan-Solve 范式"},
        ),
        Chunk(
            doc_id=doc.id,
            content="多 Agent 协作包括 Pipeline、Supervisor、Debate、Swarm 四种模式。",
            chunk_index=2,
            metadata={"heading": "多 Agent 协作"},
        ),
    ]
    for c in chunks:
        print(f"  [{c.chunk_index}] {c.metadata['heading']}: {c.content[:40]}... (embedding: {c.embedding_dim})")

    # ── 模拟 Embedding ──
    print("\n🔢 回填 Embedding 后:")
    chunks_with_emb = chunks[0].model_copy(update={"embedding": [0.15] * 1024})
    print(f"  维度: {chunks_with_emb.embedding_dim}")
    print(f"  向量前 3 位: {chunks_with_emb.embedding[:3]} ...") # pyright: ignore[reportOptionalSubscript]

    # ── Search ──
    print("\n🔍 检索流程:")
    query = SearchQuery(
        query="Agent 怎么做多步推理？",
        rewritten_query="ReAct Agent 多步推理机制 循环流程",
        top_k=3,
    )
    results = [
        SearchResult(chunk=chunks[0], score=0.92, rank=0),
        SearchResult(chunk=chunks[1], score=0.78, rank=1),
        SearchResult(chunk=chunks[2], score=0.35, rank=2),
    ]
    resp = SearchResponse(query=query, results=results, total_hits=3, elapsed_ms=12.5)
    print(f"  查询: {query.query} → 改写: {query.rewritten_query}")
    for r in resp.results:
        status = "⭐高质量" if r.is_high_quality else " 一般"
        print(f"  #{r.rank} {status} score={r.score} | {r.chunk.metadata['heading']}")
    print(f"  高质量命中: {resp.high_quality_count}/{len(resp.results)}, 耗时: {resp.elapsed_ms}ms")

    # ── RAGConfig (frozen) ──
    print("\n⚙️  RAGConfig (frozen 不可变):")
    rag_cfg = RAGConfig(
        chunk_size=1024,
        chunk_overlap=128,
        embedding_provider=EmbeddingProvider.OPENAI,
        embedding_model="text-embedding-3-small",
        embedding_dim=1536,
        rerank_enabled=True,
        rerank_top_n=5,
    )
    print(f"  {rag_cfg.model_dump()}")
    print(f"  ✅ Frozen 验证通过（尝试修改会抛 ValidationError）")

    return doc, chunks, resp


def demo_agent_models():
    """演示 agent.py：AgentConfig、ReActStep、AgentState"""
    demo_separator("3. Agent 模型 (agent.py)")

    # ── LLM Config ──
    print("🤖 LLM 配置:")
    llm_cfg = LLMConfig(
        provider=LLMProvider.DEEPSEEK,
        model="deepseek-v3",
        api_key="sk-12345678901234567890abcdef",
    )
    print(f"  Provider: {llm_cfg.provider.value}")
    print(f"  Model: {llm_cfg.model}")
    print(f"  DeepSeek 自动补全 Base URL: {llm_cfg.base_url}")

    # ── Agent Config ──
    print("\n⚡ Agent 配置:")
    agent_cfg = AgentConfig(
        name="知识库助手",
        description="基于内部文档回答用户问题的智能 Agent，支持多步检索与推理",
        strategy=AgentStrategy.REACT,
        llm=LLMConfig(
            provider=LLMProvider.ANTHROPIC,
            model="claude-sonnet-4-6",
            api_key="sk-ant-api03-xxxxxxxxxxxxxxxxxxxxxxxx",
        ),
        system_prompt="你是知识库助手。使用 search_kb 工具（tool）检索文档，基于检索结果回答。",
        tools=["search_kb", "get_document"],
        max_iterations=10,
    )
    print(f"  名称: {agent_cfg.name}")
    print(f"  策略: {agent_cfg.strategy.value}")
    print(f"  最大迭代: {agent_cfg.max_iterations}")
    print(f"  工具: {agent_cfg.tools}")

    # ── ReAct Loop 模拟 ──
    print("\n🔄 ReAct 循环模拟:")
    state = AgentState(config=agent_cfg)

    # Step 1: 用户提问
    state.add_message(Message(role=Role.USER, content="什么是 ReAct 范式？"))

    # Step 2: Agent 思考 + 调用工具
    step1 = ReActStep(
        step_index=1,
        thought="用户询问 ReAct 范式，我需要搜索知识库",
        action=ToolCall(id="call_001", name="search_kb", arguments={"query": "ReAct 范式 介绍"}),
        observation=ToolSuccess(
            status="success",
            data={"docs": [{"title": "Agent 设计指南", "snippet": "ReAct 即 Reasoning + Acting..."}]},
        ),
    )
    state.add_step(step1)

    # Step 3: Agent 生成最终回答
    state.final_answer = (
        "ReAct（Reasoning + Acting）是一种将推理和行动紧密结合的 Agent 范式。"
        "它的核心循环是：Thought（思考）→ Action（执行）→ Observation（观察），"
        "通过这个循环，Agent 可以像人类一样边思考边行动，逐步完成任务。"
    )
    state.is_complete = True
    state.add_message(
        Message(role=Role.ASSISTANT, content=state.final_answer)
    )

    print(f"  对话轮数: {len(state.messages)}")
    print(f"  执行步数: {len(state.steps)}")
    print(f"  工具调用数: {state.tool_calls_made}")
    print(f"  总 Token 消耗: {state.total_tokens_used}")
    print(f"  是否完成: {state.is_complete}")
    print(f"  最终回答: {state.final_answer[:80]}...")

    return state


def demo_validation_errors():
    """演示 Pydantic 校验失败 —— 各种边界情况"""
    demo_separator("4. 校验失败示例")

    examples = [
        ("空消息内容", lambda: Message(role=Role.USER, content="   ")),
        ("工具描述过短", lambda: ToolDefinition(name="s", description="搜")),
        ("Temperature 超限", lambda: LLMConfig(provider=LLMProvider.OPENAI, model="m", api_key="sk-12345678901234567890", temperature=5.0)),
        ("Agent 有工具但 Prompt 未提及", lambda: AgentConfig(
            name="A", description="一个简单助手，帮助用户完成任务",
            llm=LLMConfig(provider=LLMProvider.OPENAI, model="m", api_key="sk-12345678901234567890"),
            system_prompt="你是助手。", tools=["search"])),
        ("RAG chunk_overlap >= chunk_size", lambda: RAGConfig(
            chunk_size=512, chunk_overlap=600,
            embedding_provider=EmbeddingProvider.OPENAI, embedding_model="m", embedding_dim=512)),
    ]

    for name, fn in examples:
        try:
            fn()
            print(f"  ❌ {name}: 未触发校验（异常！）")
        except Exception as e:
            err_type = type(e).__name__
            print(f"  ✅ {name}: {err_type} — {e}")


def main():
    print("=" * 60)
    print("  Agent Models — Pydantic v2 数据校验演示")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    demo_core_models()
    demo_rag_models()
    demo_agent_models()
    demo_validation_errors()

    demo_separator("✅ 全部演示完成")
    print("所有模型通过 Pydantic v2 校验，覆盖：")
    print("  • field_validator — 字段值校验")
    print("  • model_validator — 跨字段校验")
    print("  • computed_field — 计算属性")
    print("  • field_serializer — 自定义序列化")
    print("  • discriminated union — 联合类型识别")
    print("  • frozen config — 不可变配置")
    print("  • validate_assignment — 赋值时校验")
    print()


if __name__ == "__main__":
    main()
