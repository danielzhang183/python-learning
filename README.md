# Python Learning — Phase 0: Pydantic 数据校验与工程规范

Agent 应用开发转型学习阶段 0 的配套项目，演示 Python 工程能力：

- **Pydantic v2** 数据模型：field_validator、model_validator、discriminated union、computed_field
- **类型标注**：完整类型提示 + mypy strict 模式
- **异步编程**：async/await 服务层
- **测试**：pytest + pytest-asyncio
- **工程结构**：src layout、pyproject.toml、ruff 格式化

## 项目结构

```
python-learning/
├── pyproject.toml
├── src/agent_models/
│   ├── __init__.py
│   ├── core.py       # Message、ToolDefinition、ToolCall、ToolResult
│   ├── agent.py      # AgentConfig、AgentState、ReActStep
│   └── rag.py        # Document、Chunk、SearchQuery、SearchResult、RAGConfig
├── tests/
│   ├── test_core.py
│   ├── test_agent.py
│   └── test_rag.py
└── examples/
    └── demo.py       # 可直接运行，展示所有模型用法
```

## 快速开始

```bash
# 创建虚拟环境
python -m venv .venv && source .venv/bin/activate

# 安装依赖
pip install -e ".[dev]"

# 运行示例
python examples/demo.py

# 运行测试
pytest -v
```
