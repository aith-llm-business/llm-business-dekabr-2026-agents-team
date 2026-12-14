"""
Единая схема результата работы агента DataAnalyst.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TokenCounts(BaseModel):
    """Счётчики токенов за один запрос."""

    input_tokens: int = 0
    output_tokens: int = 0


class SourceItem(BaseModel):
    """Источник данных, использованный агентом."""

    table_name: str


class HistoryItem(BaseModel):
    """Элемент истории диалога."""

    role: str
    content: str = ""

    # Для сообщений роли "tool": вызванный инструмент и его результат
    tool_name: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    tool_result: Optional[str] = None

    # Для сообщений роли "assistant" с вызовами инструментов
    tool_names: Optional[List[str]] = None
    tool_args_list: Optional[List[Dict[str, Any]]] = None


class DataAnalystOutput(BaseModel):
    """Результат работы агента."""

    message: str
    history: List[HistoryItem] = Field(default_factory=list)
    sources: List[List[SourceItem]] = Field(default_factory=list)
    token_counts: TokenCounts = Field(default_factory=TokenCounts)
    latency: float = 0.0
