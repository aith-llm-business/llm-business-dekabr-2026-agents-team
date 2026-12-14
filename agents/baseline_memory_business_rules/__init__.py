"""
Агент DataAnalyst по корпоративной БД с памятью и бизнес-правилами.

Отличие от baseline_memory: в системный промпт добавляются бизнес-правила
работы с данными из md файлов пакета.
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
    MAX_PARALLEL_WORKERS,
    load_business_rules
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
    "load_business_rules",
]
