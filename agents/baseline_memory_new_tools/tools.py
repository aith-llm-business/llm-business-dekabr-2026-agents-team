"""
Инструменты для агента DataAnalyst с памятью и поиском по документам.

Содержит:
- search_tables: Гибридный поиск таблиц в LanceDB
- execute_sql: Выполнение SQL запросов к SQLite
- save_note: Сохранить заметку
- list_notes: Список ключей заметок
- read_notes: Прочитать заметки
- save_findings: Сохранить находки
- инструменты поиска по документам (см. opensearch_tools.py)
"""

import json
import re
import sqlite3
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field

from agents.baseline_memory_new_tools.config import (
    LANCEDB_PATH,
    LANCEDB_TABLE_NAME,
    SQLITE_DB_PATH,
    DEFAULT_SEARCH_K,
    DEFAULT_VECTOR_WEIGHT
)
from db_tools.connection_providers import SQLiteThreadLocalProvider, ConnectionProvider

from agents.baseline_memory_new_tools.opensearch_tools import (
    SearchBestPracticesTool,
    SearchMeetingSummariesTool,
    SearchStrategicDocumentsTool,
    FetchRelevantChunksTool,
    create_opensearch_tools,
    get_opensearch_tools_schema,
)

# Импорт инструментов для гибридного поиска
try:
    from vector_db_tools.lancedb.hybrid_search import HybridSearch
    HYBRID_SEARCH_AVAILABLE = True
except ImportError:
    HYBRID_SEARCH_AVAILABLE = False
    print("Предупреждение: vector_db_tools не доступен, поиск таблиц будет ограничен")


# =============================================================================
# КЛАССЫ ДАННЫХ
# =============================================================================

@dataclass
class TableInfo:
    """Информация о найденной таблице."""

    table_name: str
    description: str
    columns: List[str] = field(default_factory=list)
    uniq_id: str = ""
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь."""
        return {
            "table_name": self.table_name,
            "description": self.description,
            "columns": self.columns,
            "uniq_id": self.uniq_id,
            "score": self.score
        }


@dataclass
class Finding:
    """Находка агента."""

    question: str
    answer: str
    evidence: str

    def to_dict(self) -> Dict[str, Any]:
        """Конвертация в словарь."""
        return {
            "question": self.question,
            "answer": self.answer,
            "evidence": self.evidence
        }


# =============================================================================
# ХРАНИЛИЩЕ ПАМЯТИ
# =============================================================================

class MemoryStore:
    """
    Хранилище памяти агента.

    Содержит:
    - Заметки (notes): словарь key -> content
    - Находки (findings): список Finding
    """

    def __init__(self):
        self._notes: Dict[str, str] = {}
        self._findings: List[Finding] = []

    # --- Методы для работы с заметками ---

    def save_note(self, key: str, content: str) -> str:
        """
        Сохранение заметки.

        Args:
            key: Ключ заметки
            content: Содержимое заметки

        Returns:
            Подтверждение сохранения
        """
        self._notes[key] = content
        return f"Заметка '{key}' сохранена."

    def list_notes(self) -> List[str]:
        """Получение списка всех ключей заметок."""
        return list(self._notes.keys())

    def read_notes(self, key: Optional[str] = None) -> Dict[str, str] | str:
        """
        Чтение заметок.

        Args:
            key: Ключ заметки (если None, возвращает все заметки)

        Returns:
            Словарь заметок или содержимое конкретной заметки
        """
        if key is None:
            return self._notes.copy() if self._notes else "Заметки не найдены."

        if key in self._notes:
            return self._notes[key]

        return f"Заметка с ключом '{key}' не найдена."

    def get_notes(self) -> Dict[str, str]:
        """Получение всех заметок (для внешнего доступа)."""
        return self._notes.copy()

    # --- Методы для работы с находками ---

    def save_finding(self, question: str, answer: str, evidence: str) -> str:
        """
        Сохранение находки.

        Args:
            question: Вопрос
            answer: Ответ
            evidence: Доказательства/обоснование

        Returns:
            Подтверждение сохранения
        """
        finding = Finding(
            question=question,
            answer=answer,
            evidence=evidence
        )
        self._findings.append(finding)
        return f"Находка сохранена. Всего находок: {len(self._findings)}"

    def get_findings(self) -> List[Finding]:
        """Получение всех находок."""
        return self._findings.copy()

    def read_findings(self) -> str:
        """
        Чтение всех находок в форматированном виде.

        Returns:
            Строка с форматированным списком находок
        """
        if not self._findings:
            return "Находки не найдены."

        lines = [f"Всего находок: {len(self._findings)}\n"]

        for i, finding in enumerate(self._findings, 1):
            lines.append(f"--- Находка {i} ---")
            lines.append(f"Вопрос: {finding.question}")
            lines.append(f"Ответ: {finding.answer}")
            lines.append(f"Доказательства: {finding.evidence}")
            lines.append("")

        return "\n".join(lines)

    def clear(self) -> None:
        """Очистка всей памяти."""
        self._notes.clear()
        self._findings.clear()


# =============================================================================
# ИСТОРИЯ SQL ЗАПРОСОВ
# =============================================================================

class SQLHistory:
    """История SQL запросов с отслеживанием использованных таблиц."""

    def __init__(self):
        self._queried_tables: List[str] = []
        self._queries: List[Dict[str, Any]] = []

    def add_query(self, query: str, tables: List[str], success: bool, result_count: int = 0) -> None:
        """Добавление записи о SQL запросе."""
        for table in tables:
            if table not in self._queried_tables:
                self._queried_tables.append(table)

        self._queries.append({
            "query": query,
            "tables": tables,
            "success": success,
            "result_count": result_count
        })

    def get_queried_tables(self) -> List[str]:
        """Получение списка запрошенных таблиц."""
        return self._queried_tables.copy()

    def get_queries(self) -> List[Dict[str, Any]]:
        """Получение истории запросов."""
        return self._queries.copy()

    def clear(self) -> None:
        """Очистка истории."""
        self._queried_tables = []
        self._queries = []


# =============================================================================
# ИНСТРУМЕНТЫ
# =============================================================================

class SearchTablesTool:
    """
    Инструмент для поиска таблиц через гибридный поиск.

    Использует LanceDB для семантического и полнотекстового поиска.
    """

    def __init__(
        self,
        db_path: str = LANCEDB_PATH,
        table_name: str = LANCEDB_TABLE_NAME
    ):
        self.db_path = db_path
        self.table_name = table_name
        self._searcher = None

    def _get_searcher(self):
        """Получение экземпляра поиска."""
        if self._searcher is None and HYBRID_SEARCH_AVAILABLE:
            self._searcher = HybridSearch(
                db_path=self.db_path,
                table_name=self.table_name
            )
        return self._searcher

    def run(
        self,
        query: str,
        k: int = DEFAULT_SEARCH_K,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT
    ) -> Tuple[str, List[TableInfo]]:
        """
        Выполнение поиска таблиц.

        Args:
            query: Поисковый запрос
            k: Количество результатов
            vector_weight: Вес векторного поиска (0-1)

        Returns:
            Кортеж (строка результата для агента, список TableInfo)
        """
        if not HYBRID_SEARCH_AVAILABLE:
            return "Ошибка: Модуль гибридного поиска недоступен", []

        try:
            searcher = self._get_searcher()
            if searcher is None:
                return "Ошибка: Не удалось инициализировать поиск", []

            # Выполняем гибридный поиск
            results = searcher.hybrid_search(
                query=query,
                k=k,
                vector_weight=vector_weight
            )

            if not results:
                return "Таблицы не найдены по вашему запросу. Попробуйте переформулировать запрос.", []

            # Парсим результаты
            tables = []
            output_lines = ["Найденные таблицы:\n"]

            for i, result in enumerate(results, 1):
                table_info = self._parse_search_result(result)
                tables.append(table_info)

                output_lines.append(f"{i}. Таблица: {table_info.table_name}")
                output_lines.append(f"   Описание: {table_info.description}")
                if table_info.columns:
                    output_lines.append(f"   Поля: {', '.join(table_info.columns)}")
                output_lines.append(f"   Релевантность: {table_info.score:.3f}")
                output_lines.append("")

            return "\n".join(output_lines), tables

        except Exception as e:
            return f"Ошибка при поиске таблиц: {str(e)}", []

    def _parse_search_result(self, result) -> TableInfo:
        """
        Парсинг результата поиска в TableInfo.

        Ожидаемый формат текста в LanceDB:
        "Таблица: table_name\nОписание: description\nПоля: col1, col2, col3"
        """
        text = result.text
        score = result.score

        table_name = ""
        description = ""
        columns = []
        uniq_id = ""

        # Пытаемся парсить структурированный текст
        lines = text.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("Таблица:"):
                table_name = line.replace("Таблица:", "").strip()
            elif line.startswith("Описание:"):
                description = line.replace("Описание:", "").strip()
            elif line.startswith("Поля:"):
                cols_str = line.replace("Поля:", "").strip()
                columns = [c.strip() for c in cols_str.split(",") if c.strip()]
            elif line.startswith("uniq_id:"):
                uniq_id = line.replace("uniq_id:", "").strip()

        # Если не удалось распарсить, используем весь текст как описание
        if not table_name:
            # Пытаемся извлечь имя таблицы из текста
            match = re.search(r"(\w+)", text)
            if match:
                table_name = match.group(1)
            description = text[:200]

        return TableInfo(
            table_name=table_name,
            description=description,
            columns=columns,
            uniq_id=uniq_id or table_name,  # Используем table_name как fallback
            score=score
        )


class ExecuteSQLTool:
    """
    Инструмент для выполнения SQL запросов к SQLite базе данных.

    ВНИМАНИЕ: Поддерживает только чтение данных (SELECT, PRAGMA).
    Запросы INSERT, UPDATE, DELETE, DROP и другие модифицирующие запросы запрещены.

    Отслеживает использованные таблицы для отчёта.

    Использует thread-local провайдер соединений для безопасной работы
    в многопоточной среде (параллельные tool calls).
    """

    # Разрешённые типы SQL запросов (только чтение)
    ALLOWED_QUERY_TYPES = {"SELECT", "PRAGMA", "WITH"}

    def __init__(
        self,
        db_path: str = SQLITE_DB_PATH,
        history: Optional[SQLHistory] = None,
        connection_provider: Optional[ConnectionProvider] = None
    ):
        """
        Инициализация инструмента SQL.

        Args:
            db_path: Путь к файлу SQLite базы данных
            history: Объект для отслеживания истории запросов
            connection_provider: Провайдер соединений (если None, создаётся thread-local)
        """
        self.db_path = db_path
        self.history = history or SQLHistory()

        # Используем thread-local провайдер для безопасной работы в многопоточной среде
        self._provider = connection_provider or SQLiteThreadLocalProvider(db_path)

    def _get_connection(self) -> sqlite3.Connection:
        """Получение thread-local соединения с базой."""
        return self._provider.get_connection()

    def _extract_tables(self, query: str) -> List[str]:
        """Извлечение имён таблиц из SQL запроса."""
        tables = []

        # Простые паттерны для извлечения имён таблиц
        patterns = [
            r'FROM\s+(\w+)',
            r'JOIN\s+(\w+)',
            r'INTO\s+(\w+)',
            r'UPDATE\s+(\w+)',
        ]

        query_upper = query.upper()
        for pattern in patterns:
            matches = re.findall(pattern, query_upper, re.IGNORECASE)
            tables.extend(matches)

        return list(set(tables))

    def _validate_query(self, query: str) -> Tuple[bool, str]:
        """
        Проверка, что запрос только для чтения.

        Args:
            query: SQL запрос

        Returns:
            Кортеж (валиден ли запрос, сообщение об ошибке)
        """
        # Получаем первый значимый токен запроса
        query_stripped = query.strip().upper()

        # Пропускаем комментарии и пробелы
        while query_stripped.startswith("--") or query_stripped.startswith("/*"):
            if query_stripped.startswith("--"):
                # Пропускаем однострочный комментарий
                idx = query_stripped.find("\n")
                if idx == -1:
                    query_stripped = ""
                    break
                query_stripped = query_stripped[idx + 1:].strip()
            elif query_stripped.startswith("/*"):
                # Пропускаем многострочный комментарий
                idx = query_stripped.find("*/")
                if idx == -1:
                    break
                query_stripped = query_stripped[idx + 2:].strip()

        if not query_stripped:
            return False, "Пустой запрос"

        # Получаем тип запроса
        first_word = query_stripped.split()[0] if query_stripped.split() else ""

        # Проверяем на WITH (CTE) - он может содержать SELECT
        if first_word == "WITH":
            return True, ""

        # Проверяем, что это разрешённый тип запроса
        if first_word not in self.ALLOWED_QUERY_TYPES:
            forbidden_types = {"INSERT", "UPDATE", "DELETE", "DROP", "CREATE", "ALTER", "TRUNCATE", "REPLACE"}
            if first_word in forbidden_types:
                return False, f"ЗАПРЕЩЕНО: Запросы типа {first_word} не разрешены. Инструмент поддерживает только чтение данных (SELECT)."
            return False, f"Неизвестный тип запроса: {first_word}. Разрешены только SELECT и PRAGMA."

        return True, ""

    def run(self, query: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Выполнение SQL запроса (только чтение).

        Args:
            query: SQL запрос (только SELECT, PRAGMA, WITH)

        Returns:
            Кортеж (строка результата для агента, список словарей с данными)
        """
        # Проверяем тип запроса
        is_valid, error_msg = self._validate_query(query)
        if not is_valid:
            return f"ОШИБКА: {error_msg}", []

        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Извлекаем имена таблиц для истории
            tables = self._extract_tables(query)

            # Выполняем запрос
            cursor.execute(query)

            rows = cursor.fetchall()
            if not rows:
                result_str = "Запрос выполнен успешно, но не вернул данных."
                self.history.add_query(query, tables, True, 0)
                return result_str, []

            # Конвертируем в список словарей
            columns = [description[0] for description in cursor.description]
            results = [dict(zip(columns, row)) for row in rows]

            # Формируем строку результата
            output_lines = [f"Запрос вернул {len(results)} строк:\n"]
            output_lines.append(" | ".join(columns))
            output_lines.append("-" * len(" | ".join(columns)))

            for row in results[:20]:  # Ограничиваем вывод 20 строками
                row_str = " | ".join(str(row.get(col, "")) for col in columns)
                output_lines.append(row_str)

            if len(results) > 20:
                output_lines.append(f"\n... и ещё {len(results) - 20} строк")

            self.history.add_query(query, tables, True, len(results))
            return "\n".join(output_lines), results

        except sqlite3.Error as e:
            error_msg = f"Ошибка SQL: {str(e)}"
            tables = self._extract_tables(query)
            self.history.add_query(query, tables, False, 0)
            return error_msg, []
        except Exception as e:
            error_msg = f"Ошибка выполнения: {str(e)}"
            return error_msg, []

    def close(self) -> None:
        """Закрытие всех соединений провайдера."""
        self._provider.close_all()

    def close_current(self) -> None:
        """Закрытие соединения текущего потока."""
        self._provider.close_current()

    def get_queried_tables(self) -> List[str]:
        """Получение списка запрошенных таблиц."""
        return self.history.get_queried_tables()


class SaveNoteTool:
    """Инструмент для сохранения заметок."""

    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store

    def run(self, key: str, content: str) -> str:
        """
        Сохранение заметки.

        Args:
            key: Ключ заметки
            content: Содержимое заметки

        Returns:
            Подтверждение сохранения
        """
        return self.memory_store.save_note(key, content)


class ListNotesTool:
    """Инструмент для получения списка ключей заметок."""

    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store

    def run(self) -> str:
        """
        Получение списка всех ключей заметок.

        Returns:
            Строка со списком ключей или сообщение об отсутствии заметок
        """
        keys = self.memory_store.list_notes()

        if not keys:
            return "Заметки не найдены. Используйте save_note для сохранения заметок."

        lines = [f"Сохранённые заметки ({len(keys)}):"]
        for i, key in enumerate(keys, 1):
            lines.append(f"  {i}. {key}")

        return "\n".join(lines)


class ReadNotesTool:
    """Инструмент для чтения заметок."""

    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store

    def run(self, key: Optional[str] = None) -> str:
        """
        Чтение заметок.

        Args:
            key: Ключ заметки (если None, возвращает все заметки)

        Returns:
            Содержимое заметки или всех заметок
        """
        if key is None or key == "":
            # Возвращаем все заметки
            notes = self.memory_store.read_notes()

            if isinstance(notes, str):
                return notes

            if not notes:
                return "Заметки не найдены."

            lines = [f"Все сохранённые заметки ({len(notes)}):\n"]
            for k, content in notes.items():
                lines.append(f"=== {k} ===")
                lines.append(content)
                lines.append("")

            return "\n".join(lines)

        # Возвращаем конкретную заметку
        result = self.memory_store.read_notes(key)
        return result


class SaveFindingsTool:
    """Инструмент для сохранения находок."""

    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store

    def run(self, question: str, answer: str, evidence: str) -> str:
        """
        Сохранение находки.

        Args:
            question: Вопрос
            answer: Ответ
            evidence: Доказательства/обоснование

        Returns:
            Подтверждение сохранения
        """
        return self.memory_store.save_finding(question, answer, evidence)


# =============================================================================
# ФУНКЦИИ ДЛЯ СОЗДАНИЯ ИНСТРУМЕНТОВ
# =============================================================================

def create_tools() -> Tuple[
    SearchTablesTool,
    ExecuteSQLTool,
    SaveNoteTool,
    ListNotesTool,
    ReadNotesTool,
    SaveFindingsTool,
    MemoryStore,
    SearchBestPracticesTool,
    SearchMeetingSummariesTool,
    SearchStrategicDocumentsTool,
    FetchRelevantChunksTool,
]:
    """
    Создание экземпляров всех инструментов.

    Returns:
        Кортеж (search_tables, execute_sql, save_note, list_notes, read_notes,
        save_findings, memory_store, search_best_practices,
        search_meeting_summaries, search_strategic_documents,
        fetch_relevant_chunks)
    """
    sql_history = SQLHistory()
    memory_store = MemoryStore()

    search_tables = SearchTablesTool()
    execute_sql = ExecuteSQLTool(history=sql_history)
    save_note = SaveNoteTool(memory_store)
    list_notes = ListNotesTool(memory_store)
    read_notes = ReadNotesTool(memory_store)
    save_findings = SaveFindingsTool(memory_store)

    # Доменные инструменты поиска по неструктурированным индексам OpenSearch
    (
        search_best_practices,
        search_meeting_summaries,
        search_strategic_documents,
        fetch_relevant_chunks,
    ) = create_opensearch_tools()

    return (
        search_tables,
        execute_sql,
        save_note,
        list_notes,
        read_notes,
        save_findings,
        memory_store,
        search_best_practices,
        search_meeting_summaries,
        search_strategic_documents,
        fetch_relevant_chunks,
    )


def get_tools_schema() -> List[Dict[str, Any]]:
    """
    Получение схемы инструментов для LLM function calling.

    Returns:
        Список схем инструментов в формате OpenAI
    """
    return [
        *get_opensearch_tools_schema(),
        {
            "type": "function",
            "function": {
                "name": "search_tables",
                "description": "Поиск подходящих таблиц в базе данных через гибридный поиск",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Поисковый запрос для поиска таблиц"
                        },
                        "k": {
                            "type": "integer",
                            "description": "Количество результатов (по умолчанию 5)",
                            "default": 5
                        },
                        "vector_weight": {
                            "type": "number",
                            "description": "Вес векторного поиска от 0 до 1 (по умолчанию 0.7)",
                            "default": 0.7
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "execute_sql",
                "description": "Выполнение SQL запроса к базе данных SQLite (только SELECT - только чтение данных)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "SQL запрос для выполнения. ВАЖНО: Разрешены только запросы SELECT, PRAGMA и WITH. INSERT, UPDATE, DELETE запрещены."
                        }
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "save_note",
                "description": "Сохранить заметку в память агента для использования в дальнейшей работе",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Ключ/название заметки для последующего поиска"
                        },
                        "content": {
                            "type": "string",
                            "description": "Содержимое заметки"
                        }
                    },
                    "required": ["key", "content"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "list_notes",
                "description": "Получить список всех сохранённых ключей заметок",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_notes",
                "description": "Прочитать заметки из памяти. Если ключ не указан, возвращает все заметки.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                            "description": "Ключ заметки для чтения. Если не указан, возвращаются все заметки.",
                            "default": ""
                        }
                    },
                    "required": []
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "save_findings",
                "description": "Сохранить ключевую находку (вопрос, ответ, доказательства) для использования в финальном ответе",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {
                            "type": "string",
                            "description": "Вопрос или аспект исследования"
                        },
                        "answer": {
                            "type": "string",
                            "description": "Ответ на вопрос или найденная информация"
                        },
                        "evidence": {
                            "type": "string",
                            "description": "Доказательства, источники или обоснование ответа"
                        }
                    },
                    "required": ["question", "answer", "evidence"]
                }
            }
        }
    ]
