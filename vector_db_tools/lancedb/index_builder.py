"""
Построение индекса описаний таблиц в LanceDB.

Формат текста записи (его разбирает инструмент search_tables):
"Таблица: table_name\nОписание: description\nПоля: col1, col2, col3"
"""

from typing import Any, Dict, List, Optional

import lancedb
from lancedb.index import FTS

from vector_db_tools.embeddings import Embedder, get_embedder


def format_table_description(table_name: str, description: str, columns: List[str]) -> str:
    """Формирование текста описания таблицы для индекса."""
    return f"Таблица: {table_name}\nОписание: {description}\nПоля: {', '.join(columns)}"


def build_table_index(
    db_path: str,
    index_table_name: str,
    tables: List[Dict[str, Any]],
    embedder: Optional[Embedder] = None
) -> int:
    """
    Создание (с перезаписью) индекса описаний таблиц.

    Args:
        db_path: Путь к LanceDB
        index_table_name: Имя таблицы индекса в LanceDB
        tables: Описания таблиц: {"table_name": str, "description": str, "columns": List[str]}
        embedder: Эмбеддер (по умолчанию — из конфигурации)

    Returns:
        Количество проиндексированных таблиц
    """
    embedder = embedder or get_embedder()

    texts = [
        format_table_description(table["table_name"], table["description"], table["columns"])
        for table in tables
    ]
    vectors = embedder.embed(texts)

    records = [
        {"id": table["table_name"], "table_name": table["table_name"], "text": text, "vector": vector}
        for table, text, vector in zip(tables, texts, vectors)
    ]

    index_table = lancedb.connect(db_path).create_table(index_table_name, data=records, mode="overwrite")
    # Полнотекстовый индекс с русской морфологией
    index_table.create_index("text", config=FTS(language="Russian", stem=True), replace=True)

    return len(records)
