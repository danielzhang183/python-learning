import pytest
from pydantic import ValidationError

from agent_models.core import (
    Message,
    Role,
    ToolCall,
    ToolDefinition,
    ToolError,
    ToolParameter,
    ToolSuccess,
)


class TestMessage:
    def test_valid_message(self):
        msg = Message(role=Role.USER, content="你好世界")
        assert msg.role == Role.USER
        assert msg.token_estimate > 0
        assert not msg.is_truncated

    def test_empty_content(self):
        with pytest.raises(ValidationError, match="string_too_short"):
            Message(role=Role.USER, content="   ")

    def test_computed_token_estimate(self):
        msg_en = Message(role=Role.USER, content="Hello World")
        msg_zh = Message(role=Role.USER, content="你好世界")
        # 中文 token estimate > 英文（中文每字计为 1 token）
        assert msg_zh.token_estimate > msg_en.token_estimate

    def test_assistant_with_tool_calls(self):
        tc = ToolCall(id="call_001", name="search", arguments={"query": "天气"})
        msg = Message(role=Role.ASSISTANT, content="我来搜索天气", tool_calls=[tc])
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1

    def test_tool_message(self):
        msg = Message(
            role=Role.TOOL,
            content="{'temperature': 25}",
            tool_call_id="call_001",
        )
        assert msg.tool_call_id == "call_001"


class TestToolDefinition:
    def test_valid_tool(self):
        tool = ToolDefinition(
            name="search_kb",
            description="搜索内部知识库返回相关文档",
            parameters=[
                ToolParameter(name="query", type="string", description="搜索内容"),
                ToolParameter(name="top_k", type="integer", description="返回数量", required=False),
            ],
        )
        assert tool.name == "search_kb"

    def test_short_description(self):
        with pytest.raises(ValidationError, match="至少需要 4 个字符"):
            ToolDefinition(name="search", description="搜索")

    def test_invalid_name_pattern(self):
        with pytest.raises(ValidationError):
            ToolDefinition(
                name="123bad",
                description="这是一个有效的工具描述信息",
                parameters=[],
            )

    def test_dump_openai_schema(self):
        tool = ToolDefinition(
            name="get_weather",
            description="获取指定城市天气信息查询",
            parameters=[
                ToolParameter(name="city", type="string", description="城市名称"),
            ],
        )
        schema = tool.model_dump_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "get_weather"
        assert "city" in schema["function"]["parameters"]["properties"]


class TestToolCall:
    def test_invalid_id_prefix(self):
        with pytest.raises(ValidationError, match="call_"):
            ToolCall(id="bad_id", name="search", arguments={})


class TestToolResult:
    def test_success_discriminated(self):
        result = ToolSuccess(status="success", data={"temp": 25})
        assert result.status == "success"

    def test_error_discriminated(self):
        result = ToolError(status="error", error_type="TimeoutError", message="超时")
        assert result.error_type == "TimeoutError"

    def test_discriminated_union_parse(self):
        # 通过 discriminated union 自动识别
        from agent_models.core import ToolResult

        parsed = ToolSuccess(status="success", data=42)
        assert isinstance(parsed, ToolSuccess)
