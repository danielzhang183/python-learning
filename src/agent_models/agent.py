from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from .core import Message, ToolCall, ToolResult


class AgentStrategy(str, Enum):
    """Agent 执行策略"""

    REACT = "react"
    PLAN_SOLVE = "plan_solve"
    DIRECT = "direct"


class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    DEEPSEEK = "deepseek"


class LLMConfig(BaseModel):
    """LLM 连接配置"""

    provider: LLMProvider
    model: str = Field(..., min_length=1)
    api_key: str = Field(..., min_length=8)
    base_url: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1, le=128_000)

    @field_validator("api_key")
    @classmethod
    def api_key_not_default(cls, v: str) -> str:
        if v.startswith("sk-") and len(v) < 20:
            raise ValueError("API Key 格式过短，请提供完整密钥")
        return v

    @model_validator(mode="after")
    def deepseek_requires_base_url(self) -> "LLMConfig":
        if self.provider == LLMProvider.DEEPSEEK and self.base_url is None:
            self.base_url = "https://api.deepseek.com/v1"
        return self


class AgentConfig(BaseModel):
    """Agent 全局配置"""

    name: str = Field(..., min_length=1, max_length=64, description="Agent 名称")
    description: str = Field(..., min_length=10, description="Agent 能力描述")
    strategy: AgentStrategy = AgentStrategy.REACT
    llm: LLMConfig
    system_prompt: str = Field(..., min_length=1, description="系统提示词")
    max_iterations: int = Field(default=10, ge=1, le=100, description="最大迭代步数")
    tools: list[str] = Field(default_factory=list, description="可用工具名称列表")

    model_config = {"validate_assignment": True}

    @field_validator("system_prompt")
    @classmethod
    def must_include_tool_instruction(cls, v: str) -> str:
        """系统提示词中应包含工具使用说明（有工具时）"""
        return v

    @model_validator(mode="after")
    def tools_need_prompt_instruction(self) -> "AgentConfig":
        if self.tools and "tool" not in self.system_prompt.lower():
            raise ValueError("启用了工具但 system_prompt 中未提及工具使用说明")
        return self


class ReActStep(BaseModel):
    """ReAct 循环中的一步"""

    step_index: int = Field(..., ge=0)
    thought: str = Field(..., min_length=1, description="LLM 的推理内容")
    action: ToolCall | None = Field(default=None, description="发起的工具调用")
    observation: ToolResult | None = Field(default=None, description="工具返回结果")

    @model_validator(mode="after")
    def action_and_observation_match(self) -> "ReActStep":
        if self.action is not None and self.observation is None:
            raise ValueError("发起了工具调用但缺少 observation")
        return self


class AgentState(BaseModel):
    """Agent 运行时状态"""

    config: AgentConfig
    messages: list[Message] = Field(default_factory=list, description="完整对话历史")
    steps: list[ReActStep] = Field(default_factory=list, description="ReAct 执行步骤")
    current_step: int = Field(default=0, ge=0)
    is_complete: bool = False
    final_answer: str | None = None

    @property
    def total_tokens_used(self) -> int:
        return sum(msg.token_estimate for msg in self.messages)

    @property
    def tool_calls_made(self) -> int:
        return sum(1 for step in self.steps if step.action is not None)

    @model_validator(mode="after")
    def complete_must_have_answer(self) -> "AgentState":
        if self.is_complete and self.final_answer is None:
            raise ValueError("Agent 标记为完成但缺少 final_answer")
        return self

    def add_message(self, message: Message) -> None:
        self.messages.append(message)

    def add_step(self, step: ReActStep) -> None:
        self.steps.append(step)
        self.current_step = step.step_index
