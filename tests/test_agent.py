import pytest
from pydantic import ValidationError

from agent_models.agent import (
    AgentConfig,
    AgentState,
    AgentStrategy,
    LLMConfig,
    LLMProvider,
    ReActStep,
)
from agent_models.core import Message, Role, ToolCall, ToolSuccess


class TestLLMConfig:
    def test_openai_defaults(self):
        cfg = LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o",
            api_key="sk-12345678901234567890",
        )
        assert cfg.temperature == 0.7
        assert cfg.max_tokens == 4096

    def test_temperature_range(self):
        with pytest.raises(ValidationError):
            LLMConfig(
                provider=LLMProvider.OPENAI,
                model="gpt-4o",
                api_key="sk-12345678901234567890",
                temperature=3.0,
            )

    def test_deepseek_auto_base_url(self):
        cfg = LLMConfig(
            provider=LLMProvider.DEEPSEEK,
            model="deepseek-v3",
            api_key="sk-12345678901234567890",
        )
        assert cfg.base_url == "https://api.deepseek.com/v1"

    def test_openai_no_auto_base_url(self):
        cfg = LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o",
            api_key="sk-12345678901234567890",
        )
        assert cfg.base_url is None

    def test_short_api_key(self):
        with pytest.raises(ValidationError, match="API Key"):
            LLMConfig(
                provider=LLMProvider.OPENAI,
                model="gpt-4o",
                api_key="sk-short",
            )


class TestAgentConfig:
    def test_valid_config(self):
        cfg = AgentConfig(
            name="客服助手",
            description="处理用户退款和咨询请求的智能助手",
            llm=LLMConfig(
                provider=LLMProvider.ANTHROPIC,
                model="claude-sonnet-4-6",
                api_key="sk-ant-api03-xxxxxxxxxxxxx",
            ),
            system_prompt="你是一个客服助手。使用工具（tool）来查询订单和处理退款。",
            tools=["search_orders", "process_refund"],
        )
        assert cfg.strategy == AgentStrategy.REACT
        assert cfg.max_iterations == 10

    def test_tools_require_prompt_mention(self):
        with pytest.raises(ValidationError, match="工具"):
            AgentConfig(
                name="助手",
                description="处理用户退款和咨询请求的智能助手",
                llm=LLMConfig(
                    provider=LLMProvider.OPENAI,
                    model="gpt-4o",
                    api_key="sk-12345678901234567890",
                ),
                system_prompt="你是一个助手。",  # 没提到 tool
                tools=["search"],
            )

    def test_validate_assignment(self):
        cfg = AgentConfig(
            name="助手",
            description="处理用户退款和咨询请求的智能助手",
            llm=LLMConfig(
                provider=LLMProvider.OPENAI,
                model="gpt-4o",
                api_key="sk-12345678901234567890",
            ),
            system_prompt="你是一个助手。",
        )
        # validate_assignment=True 保证赋值时也会校验
        with pytest.raises(ValidationError):
            cfg.max_iterations = 200  # 超出上限 100


class TestReActStep:
    def test_missing_observation(self):
        tc = ToolCall(id="call_001", name="search", arguments={})
        with pytest.raises(ValidationError, match="observation"):
            ReActStep(step_index=0, thought="需要搜索", action=tc)


class TestAgentState:
    @pytest.fixture
    def basic_state(self):
        return AgentState(
            config=AgentConfig(
                name="测试Agent",
                description="用于测试的最小配置 Agent",
                llm=LLMConfig(
                    provider=LLMProvider.OPENAI,
                    model="gpt-4o",
                    api_key="sk-12345678901234567890",
                ),
                system_prompt="你是一个测试助手。",
            ),
        )

    def test_total_tokens(self, basic_state):
        basic_state.add_message(Message(role=Role.USER, content="Hello"))
        basic_state.add_message(Message(role=Role.ASSISTANT, content="Hi there!"))
        assert basic_state.total_tokens_used > 0

    def test_tool_calls_made(self, basic_state):
        tc = ToolCall(id="call_001", name="search", arguments={})
        step = ReActStep(
            step_index=0,
            thought="需要搜索",
            action=tc,
            observation=ToolSuccess(status="success", data={"result": "found"}),
        )
        basic_state.add_step(step)
        assert basic_state.tool_calls_made == 1

    def test_complete_without_answer(self):
        with pytest.raises(ValidationError, match="final_answer"):
            AgentState(
                config=AgentConfig(
                    name="测试Agent",
                    description="用于测试的最小配置 Agent",
                    llm=LLMConfig(
                        provider=LLMProvider.OPENAI,
                        model="gpt-4o",
                        api_key="sk-12345678901234567890",
                    ),
                    system_prompt="你是一个测试助手。",
                ),
                is_complete=True,
            )
