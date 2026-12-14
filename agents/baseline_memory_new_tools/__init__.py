"""
Агент DataAnalyst по корпоративной БД с памятью и поиском по документам.

Модуль содержит:
- Агент: DataAnalystAgent для поиска и анализа данных
- Инструменты: search_tables, execute_sql, save_note, list_notes, read_notes, save_findings,
  search_best_practices, search_meeting_summaries, search_strategic_documents, fetch_relevant_chunks
- Конфигурация: настройки LLM, пути к БД, лимиты
"""

from .agent import (
    DataAnalystAgent,
    create_agent,
    run_single_query
)
from .tools import (
    SearchTablesTool,
    ExecuteSQLTool,
    SaveNoteTool,
    ListNotesTool,
    ReadNotesTool,
    SaveFindingsTool,
    MemoryStore,
    create_tools,
    get_tools_schema,
    TableInfo,
    SQLHistory,
    Finding
)
from .config import (
    BASE_URL_LLM,
    API_KEY,
    MODEL,
    SQLITE_DB_PATH,
    LANCEDB_PATH,
    LANCEDB_TABLE_NAME,
    SEARCH_LIMITS,
    MAX_TOKENS,
    TEMPERATURE,
    PARALLEL_TOOL_CALLS,
    MAX_PARALLEL_WORKERS
)

__all__ = [
    # Агент
    "DataAnalystAgent",
    "create_agent",
    "run_single_query",

    # Инструменты
    "SearchTablesTool",
    "ExecuteSQLTool",
    "SaveNoteTool",
    "ListNotesTool",
    "ReadNotesTool",
    "SaveFindingsTool",
    "MemoryStore",
    "create_tools",
    "get_tools_schema",
    "TableInfo",
    "SQLHistory",
    "Finding",

    # Конфигурация
    "BASE_URL_LLM",
    "API_KEY",
    "MODEL",
    "SQLITE_DB_PATH",
    "LANCEDB_PATH",
    "LANCEDB_TABLE_NAME",
    "SEARCH_LIMITS",
    "MAX_TOKENS",
    "TEMPERATURE",
    "PARALLEL_TOOL_CALLS",
    "MAX_PARALLEL_WORKERS",
]
