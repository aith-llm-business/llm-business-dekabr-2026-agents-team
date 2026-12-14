"""
Подготовка мок-данных: SQLite база и индекс описаний таблиц в LanceDB.

Запуск из корня проекта:
    python scripts/prepare_mock_data.py
"""

import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.baseline_memory.config import (  # noqa: E402
    LANCEDB_PATH,
    LANCEDB_TABLE_NAME,
    SQLITE_DB_PATH
)
from vector_db_tools.lancedb.index_builder import build_table_index  # noqa: E402

# =============================================================================
# МОК-ДАННЫЕ (вымышленная компания)
# =============================================================================

TABLES = [
    {
        "table_name": "departments",
        "description": "Справочник подразделений компании",
        "ddl": "department_id INTEGER PRIMARY KEY, name TEXT",
        "rows": [
            (1, "Продажи"),
            (2, "Разработка"),
            (3, "Маркетинг"),
            (4, "Поддержка клиентов"),
        ],
    },
    {
        "table_name": "employees",
        "description": "Сотрудники компании: должность, подразделение, даты приёма и увольнения",
        "ddl": (
            "employee_id INTEGER PRIMARY KEY, full_name TEXT, position TEXT, "
            "department_id INTEGER, hire_date TEXT, dismissal_date TEXT"
        ),
        "rows": [
            (1, "Иванов Иван", "Руководитель отдела", 1, "2019-03-01", None),
            (2, "Петрова Анна", "Менеджер по продажам", 1, "2021-06-15", None),
            (3, "Сидоров Пётр", "Менеджер по продажам", 1, "2022-01-10", "2025-08-31"),
            (4, "Кузнецова Мария", "Руководитель отдела", 2, "2018-09-01", None),
            (5, "Смирнов Алексей", "Разработчик", 2, "2020-02-03", None),
            (6, "Попова Елена", "Разработчик", 2, "2023-04-17", None),
            (7, "Васильев Дмитрий", "Аналитик", 2, "2022-11-01", None),
            (8, "Новикова Ольга", "Руководитель отдела", 3, "2020-07-20", None),
            (9, "Фёдоров Сергей", "Маркетолог", 3, "2024-02-12", None),
            (10, "Морозова Татьяна", "Руководитель отдела", 4, "2019-11-05", None),
            (11, "Волков Николай", "Специалист поддержки", 4, "2021-03-22", "2024-12-31"),
            (12, "Алексеева Юлия", "Специалист поддержки", 4, "2023-09-01", None),
        ],
    },
    {
        "table_name": "goals",
        "description": "Цели подразделений на год: ответственный, статус, прогресс выполнения и срок",
        "ddl": (
            "goal_id INTEGER PRIMARY KEY, title TEXT, department_id INTEGER, owner_id INTEGER, "
            "year INTEGER, status TEXT, progress INTEGER, deadline TEXT"
        ),
        "rows": [
            (1, "Увеличить выручку на 15%", 1, 1, 2025, "completed", 100, "2025-12-31"),
            (2, "Привлечь 50 новых корпоративных клиентов", 1, 2, 2025, "in_progress", 70, "2025-12-31"),
            (3, "Внедрить CRM-систему", 1, 1, 2025, "completed", 100, "2025-06-30"),
            (4, "Выпустить мобильное приложение", 2, 4, 2025, "completed", 100, "2025-09-30"),
            (5, "Снизить количество инцидентов на 30%", 2, 5, 2025, "in_progress", 60, "2025-10-31"),
            (6, "Перевести сервисы в облако", 2, 4, 2025, "not_started", 0, "2025-12-31"),
            (7, "Запустить программу лояльности", 3, 8, 2025, "completed", 100, "2025-05-31"),
            (8, "Увеличить узнаваемость бренда", 3, 9, 2025, "in_progress", 45, "2025-11-30"),
            (9, "Сократить время ответа клиенту до 2 часов", 4, 10, 2025, "completed", 100, "2025-08-31"),
            (10, "Запустить базу знаний для клиентов", 4, 12, 2025, "in_progress", 80, "2025-09-30"),
        ],
    },
    {
        "table_name": "kpi",
        "description": "Плановые и фактические значения KPI подразделений по кварталам и за год",
        "ddl": (
            "kpi_id INTEGER PRIMARY KEY, department_id INTEGER, metric_name TEXT, period TEXT, "
            "target_value REAL, actual_value REAL, unit TEXT, direction TEXT"
        ),
        "rows": [
            (1, 1, "Выручка", "2025-Q1", 100.0, 95.0, "млн руб.", "higher_is_better"),
            (2, 1, "Выручка", "2025-Q2", 110.0, 118.0, "млн руб.", "higher_is_better"),
            (3, 1, "Выручка", "2025-Q3", 115.0, 121.0, "млн руб.", "higher_is_better"),
            (4, 1, "Выручка", "2025-Q4", 125.0, 131.0, "млн руб.", "higher_is_better"),
            (5, 1, "Выручка", "2025", 450.0, 465.0, "млн руб.", "higher_is_better"),
            (6, 2, "Количество инцидентов", "2025-Q1", 40.0, 46.0, "шт.", "lower_is_better"),
            (7, 2, "Количество инцидентов", "2025-Q2", 35.0, 33.0, "шт.", "lower_is_better"),
            (8, 2, "Количество инцидентов", "2025-Q3", 30.0, 28.0, "шт.", "lower_is_better"),
            (9, 2, "Количество инцидентов", "2025-Q4", 28.0, 31.0, "шт.", "lower_is_better"),
            (10, 2, "Количество инцидентов", "2025", 133.0, 138.0, "шт.", "lower_is_better"),
            (11, 3, "Количество лидов", "2025-Q1", 800.0, 760.0, "шт.", "higher_is_better"),
            (12, 3, "Количество лидов", "2025-Q2", 900.0, 940.0, "шт.", "higher_is_better"),
            (13, 3, "Количество лидов", "2025-Q3", 950.0, 990.0, "шт.", "higher_is_better"),
            (14, 3, "Количество лидов", "2025-Q4", 1000.0, 1050.0, "шт.", "higher_is_better"),
            (15, 3, "Количество лидов", "2025", 3650.0, 3740.0, "шт.", "higher_is_better"),
            (16, 4, "Время ответа клиенту", "2025-Q1", 4.0, 4.5, "ч", "lower_is_better"),
            (17, 4, "Время ответа клиенту", "2025-Q2", 3.0, 2.8, "ч", "lower_is_better"),
            (18, 4, "Время ответа клиенту", "2025-Q3", 2.0, 1.9, "ч", "lower_is_better"),
            (19, 4, "Время ответа клиенту", "2025-Q4", 2.0, 1.8, "ч", "lower_is_better"),
            (20, 4, "Время ответа клиенту", "2025", 2.0, 2.7, "ч", "lower_is_better"),
        ],
    },
    {
        "table_name": "projects",
        "description": "Проекты компании: подразделение, статус, бюджет и сроки",
        "ddl": (
            "project_id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER, status TEXT, "
            "budget REAL, start_date TEXT, end_date TEXT"
        ),
        "rows": [
            (1, "Внедрение CRM", 1, "completed", 12.0, "2025-01-15", "2025-06-20"),
            (2, "Мобильное приложение", 2, "completed", 30.0, "2024-11-01", "2025-09-25"),
            (3, "Миграция в облако", 2, "planned", 45.0, "2025-10-01", "2026-06-30"),
            (4, "Программа лояльности", 3, "completed", 8.0, "2025-02-01", "2025-05-28"),
            (5, "База знаний", 4, "in_progress", 5.0, "2025-04-01", "2025-09-30"),
        ],
    },
]


def _columns(ddl: str) -> list[str]:
    """Имена колонок из строки DDL."""
    return [part.strip().split()[0] for part in ddl.split(",")]


def create_sqlite_db(db_path: str) -> None:
    """Создание SQLite базы с мок-таблицами (с перезаписью)."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

    conn = sqlite3.connect(path)
    for table in TABLES:
        conn.execute(f"CREATE TABLE {table['table_name']} ({table['ddl']})")
        placeholders = ", ".join("?" for _ in _columns(table["ddl"]))
        conn.executemany(
            f"INSERT INTO {table['table_name']} VALUES ({placeholders})", table["rows"]
        )
    conn.commit()
    conn.close()


def main() -> None:
    create_sqlite_db(SQLITE_DB_PATH)
    print(f"SQLite: {SQLITE_DB_PATH} (таблиц: {len(TABLES)})")

    descriptions = [
        {
            "table_name": table["table_name"],
            "description": table["description"],
            "columns": _columns(table["ddl"]),
        }
        for table in TABLES
    ]
    count = build_table_index(LANCEDB_PATH, LANCEDB_TABLE_NAME, descriptions)
    print(f"LanceDB: {LANCEDB_PATH}, таблица {LANCEDB_TABLE_NAME} (записей: {count})")


if __name__ == "__main__":
    main()
