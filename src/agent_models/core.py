from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator


class Role(str, Enum):
    """消息角色"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class Message(BaseModel):
    """LLM 对话消息"""

    role: Role
    content: str = Field(..., min_length=1, max_length=100_000, description="消息正文")

    # 工具调用相关（仅 assistant 消息含 tool_calls）
    tool_calls: list["ToolCall"] | None = Field(default=None, description="LLM 发起的工具调用")
    tool_call_id: str | None = Field(default=None, description="工具调用 ID（tool 消息）")

    model_config = {"str_strip_whitespace": True}

    @field_validator("content")
    @classmethod
    def content_must_be_meaningful(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("消息内容不能为空白")
        return v

    @computed_field
    @property
    def token_estimate(self) -> int:
        """估算 Token 数：英文约 1 token/4 chars，中文约 1 token/char"""
        chinese_chars = sum(1 for c in self.content if "一" <= c <= "鿿")
        other_chars = len(self.content) - chinese_chars
        return chinese_chars + other_chars // 4

    @computed_field
    @property
    def is_truncated(self) -> bool:
        return len(self.content) >= 100_000


# ── Tool 定义 ──────────────────────────────────────────


class ToolParameter(BaseModel):
    """工具参数定义（JSON Schema 片段）"""

    name: str
    type: Literal["string", "integer", "number", "boolean", "object", "array"]
    description: str = Field(..., min_length=1)
    required: bool = True
    enum: list[str] | None = None


class ToolDefinition(BaseModel):
    """工具定义（对应 Function Calling schema）"""

    name: str = Field(..., pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,63}$", description="函数名")
    description: str = Field(..., min_length=2, max_length=1000, description="功能描述")
    parameters: list[ToolParameter] = Field(default_factory=list)

    @field_validator("description")
    @classmethod
    def description_must_be_descriptive(cls, v: str) -> str:
        if len(v.strip()) < 4:
            raise ValueError("工具描述至少需要 4 个字符，否则 LLM 难以理解")
        return v

    def model_dump_openai_schema(self) -> dict[str, Any]:
        """转换为 OpenAI function calling 格式"""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for p in self.parameters:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


class ToolCall(BaseModel):
    """单次工具调用"""

    id: str = Field(..., description="工具调用唯一 ID")
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def id_format(cls, v: str) -> str:
        if not v.startswith("call_"):
            raise ValueError("工具调用 ID 应以 call_ 开头")
        return v


# ── 工具结果（Discriminated Union）─────────────────────


class ToolSuccess(BaseModel):
    """工具执行成功"""

    status: Literal["success"] = "success"
    data: Any = Field(..., description="工具返回的数据")


class ToolError(BaseModel):
    """工具执行失败"""

    status: Literal["error"] = "error"
    error_type: str = Field(..., description="错误类型（如 TimeoutError, ValueError）")
    message: str


ToolResult = Annotated[ToolSuccess | ToolError, Field(discriminator="status")]
