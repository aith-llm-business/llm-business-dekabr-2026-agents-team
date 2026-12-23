"""
Подготовка данных компании: SQLite база и индекс описаний таблиц в LanceDB.

Источник — открытая учебная база Microsoft AdventureWorks (OLTP), вымышленный
производитель велосипедов Adventure Works Cycles. Архив с установочным скриптом
и CSV-файлами скачивается из официального релиза microsoft/sql-server-samples
(лицензия MIT), проверяется по контрольной сумме и загружается в SQLite.

Запуск из корня проекта:
    uv run python scripts/prepare_company_data.py

Результат лежит в sources/prepared/ и в git не попадает:
    data.db    корпоративная база (только для чтения со стороны агента)
    lancedb/   индекс описаний таблиц для инструмента search_tables
    raw/       скачанный архив (кеш, повторно не скачивается)
"""

import hashlib
import json
import re
import sqlite3
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agents.baseline_memory.config import (  # noqa: E402
    LANCEDB_PATH,
    LANCEDB_TABLE_NAME,
    PREPARED_DIR,
    SQLITE_DB_PATH
)
from vector_db_tools.lancedb.index_builder import build_table_index  # noqa: E402

# =============================================================================
# ИСТОЧНИК ДАННЫХ
# =============================================================================

SOURCE_URL = (
    "https://github.com/microsoft/sql-server-samples/releases/download/"
    "adventureworks/AdventureWorks-oltp-install-script.zip"
)
# Контрольная сумма архива: сборка воспроизводима, пока релиз не изменился
SOURCE_SHA256 = "58962e94ea386ef7cd3d8a08211bfd42a79d9b81bdd68fd4b6b0051de6c5bd42"
INSTALL_SCRIPT_NAME = "instawdb.sql"

RAW_DIR = PREPARED_DIR / "raw"
ARCHIVE_PATH = RAW_DIR / "AdventureWorks-oltp-install-script.zip"

# Русские описания таблиц ведёт аналитик; по ним строится индекс поиска
CATALOG_PATH = PROJECT_ROOT / "sources" / "catalog" / "adventureworks_tables.json"

# =============================================================================
# ЧТО НЕ ЗАГРУЖАЕМ
# =============================================================================

# Таблицы без аналитической ценности: хеши паролей, платёжные карты,
# бинарные фото и документы, иллюстрации в XML и связки с ними
EXCLUDED_TABLES = {
    "Person.Password",
    "Sales.CreditCard",
    "Sales.PersonCreditCard",
    "Production.ProductPhoto",
    "Production.ProductProductPhoto",
    "Production.Document",
    "Production.ProductDocument",
    "Production.Illustration",
    "Production.ProductModelIllustration",
}

# Колонки, которые не загружаются ни в одной таблице
EXCLUDED_COLUMNS = {"rowguid"}

# Колонки, исключённые в отдельных таблицах (ссылки на незагруженные карты)
EXCLUDED_TABLE_COLUMNS = {
    "Sales.SalesOrderHeader": {"CreditCardID", "CreditCardApprovalCode"},
}

# Типы колонок, которые в SQLite не переносятся
EXCLUDED_TYPES = {"uniqueidentifier", "hierarchyid", "xml", "varbinary"}

# =============================================================================
# СООТВЕТСТВИЕ ТИПОВ T-SQL И SQLITE
# =============================================================================

INTEGER_TYPES = {"int", "smallint", "tinyint", "bigint", "bit", "flag", "namestyle"}
REAL_TYPES = {"money", "smallmoney", "decimal", "numeric", "float", "real"}
DATE_TYPES = {"date", "datetime", "datetime2", "smalldatetime"}
PADDED_TYPES = {"nchar", "char"}  # строки фиксированной длины, дополненные пробелами
# Остальные типы (nvarchar, nchar, varchar, time, Name, Phone и т. п.) — TEXT


@dataclass
class Column:
    """Колонка исходной таблицы."""

    name: str
    source_type: str  # тип T-SQL в нижнем регистре; "computed" для вычисляемых
    not_null: bool = False
    skip: bool = False
    sqlite_type: str = "TEXT"


@dataclass
class Table:
    """Исходная таблица и параметры её CSV-файла."""

    schema: str
    name: str
    columns: List[Column] = field(default_factory=list)
    csv_name: str = ""
    field_terminator: str = "\t"
    row_terminator: str = "\n"
    primary_key: List[str] = field(default_factory=list)

    @property
    def source_name(self) -> str:
        """Имя в исходной базе: Схема.Таблица."""
        return f"{self.schema}.{self.name}"

    @property
    def target_name(self) -> str:
        """Имя в SQLite: Схема_Таблица (в SQLite нет схем)."""
        return f"{self.schema}_{self.name}"

    @property
    def loaded_columns(self) -> List[Column]:
        return [column for column in self.columns if not column.skip]


@dataclass
class ForeignKey:
    """Внешний ключ исходной базы."""

    table: str  # Схема.Таблица
    columns: List[str]
    ref_table: str
    ref_columns: List[str]


# =============================================================================
# СКАЧИВАНИЕ
# =============================================================================

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive() -> Path:
    """Скачивание архива (если его нет в кеше) и проверка контрольной суммы."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not ARCHIVE_PATH.exists() or _sha256(ARCHIVE_PATH) != SOURCE_SHA256:
        print(f"Скачивание: {SOURCE_URL}")
        tmp_path = ARCHIVE_PATH.with_suffix(".part")
        with urllib.request.urlopen(SOURCE_URL, timeout=300) as response, tmp_path.open("wb") as file:
            while chunk := response.read(1 << 20):
                file.write(chunk)
        tmp_path.replace(ARCHIVE_PATH)

    actual = _sha256(ARCHIVE_PATH)
    if actual != SOURCE_SHA256:
        raise RuntimeError(
            f"Контрольная сумма архива не совпала: ожидалась {SOURCE_SHA256}, получена {actual}. "
            "Релиз AdventureWorks изменился — проверьте архив и обновите SOURCE_SHA256."
        )
    return ARCHIVE_PATH


def _decode(raw: bytes) -> str:
    """Декодирование файла архива: UTF-16 или UTF-8 по BOM, иначе UTF-8."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw[3:].decode("utf-8")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


# =============================================================================
# РАЗБОР УСТАНОВОЧНОГО СКРИПТА
# =============================================================================

_CREATE_TABLE_RE = re.compile(
    r"CREATE TABLE \[(\w+)\]\.\[(\w+)\]\((.*?)\n\) ON \[PRIMARY\]", re.S
)
_COLUMN_RE = re.compile(r"^\s*\[(\w+)\]\s+(.*)$")
_BULK_INSERT_RE = re.compile(
    r"BULK INSERT \[(\w+)\]\.\[(\w+)\] FROM '\$\(SqlSamplesSourceDataPath\)([\w.]+)'\s*WITH \((.*?)\);",
    re.S
)
_PRIMARY_KEY_RE = re.compile(
    r"ALTER TABLE \[(\w+)\]\.\[(\w+)\] WITH CHECK ADD\s+CONSTRAINT \[\w+\] PRIMARY KEY (?:NON)?CLUSTERED\s*\((.*?)\)",
    re.S
)
_ALTER_TABLE_RE = re.compile(r"ALTER TABLE \[(\w+)\]\.\[(\w+)\] ADD\s+(.*?)\nGO", re.S)
_FOREIGN_KEY_RE = re.compile(
    r"FOREIGN KEY\s*\((.*?)\)\s*REFERENCES \[(\w+)\]\.\[(\w+)\]\s*\((.*?)\)", re.S
)


def _names(fragment: str) -> List[str]:
    """Имена колонок из фрагмента вида `[A], [B]`."""
    return re.findall(r"\[(\w+)\]", fragment)


def _terminator(value: str) -> str:
    """Разделитель из опций BULK INSERT в виде обычной строки."""
    if value == "0x0a":
        return "\n"
    return value.replace("\\t", "\t").replace("\\n", "\n").replace("\\r", "\r")


def _parse_column(table: Table, name: str, definition: str) -> Column:
    """Разбор определения колонки из CREATE TABLE."""
    if definition.upper().startswith("AS "):
        # Вычисляемая колонка: значения есть в CSV, тип определяется по данным
        return Column(name=name, source_type="computed")

    type_match = re.match(r"(?:\[\w+\]\.)?\[?(\w+)\]?", definition)
    source_type = type_match.group(1).lower() if type_match else "nvarchar"

    column = Column(
        name=name,
        source_type=source_type,
        not_null="NOT NULL" in definition.upper()
    )
    column.skip = (
        source_type in EXCLUDED_TYPES
        or name in EXCLUDED_COLUMNS
        or name in EXCLUDED_TABLE_COLUMNS.get(table.source_name, set())
    )
    if source_type in INTEGER_TYPES:
        column.sqlite_type = "INTEGER"
    elif source_type in REAL_TYPES:
        column.sqlite_type = "REAL"
    return column


def parse_install_script(script: str) -> Tuple[List[Table], List[ForeignKey]]:
    """
    Разбор установочного скрипта AdventureWorks.

    Returns:
        Кортеж (таблицы с колонками и параметрами CSV, внешние ключи)
    """
    tables: Dict[str, Table] = {}

    for schema, name, body in _CREATE_TABLE_RE.findall(script):
        table = Table(schema=schema, name=name)
        for line in body.splitlines():
            match = _COLUMN_RE.match(line)
            if match:
                table.columns.append(_parse_column(table, match.group(1), match.group(2)))
        tables[table.source_name] = table

    for schema, name, csv_name, options in _BULK_INSERT_RE.findall(script):
        table = tables[f"{schema}.{name}"]
        table.csv_name = csv_name
        field_match = re.search(r"FIELDTERMINATOR\s*=\s*'([^']*)'", options)
        row_match = re.search(r"ROWTERMINATOR\s*=\s*'([^']*)'", options)
        if field_match:
            table.field_terminator = _terminator(field_match.group(1))
        if row_match:
            table.row_terminator = _terminator(row_match.group(1))

    for schema, name, key_columns in _PRIMARY_KEY_RE.findall(script):
        if f"{schema}.{name}" in tables:
            tables[f"{schema}.{name}"].primary_key = _names(key_columns)

    foreign_keys = []
    for schema, name, body in _ALTER_TABLE_RE.findall(script):
        for columns, ref_schema, ref_name, ref_columns in _FOREIGN_KEY_RE.findall(body):
            foreign_keys.append(ForeignKey(
                table=f"{schema}.{name}",
                columns=_names(columns),
                ref_table=f"{ref_schema}.{ref_name}",
                ref_columns=_names(ref_columns)
            ))

    # Оставляем только таблицы с данными, не входящие в список исключений
    selected = [
        table for table in tables.values()
        if table.csv_name and table.source_name not in EXCLUDED_TABLES
    ]
    return selected, foreign_keys


# =============================================================================
# ЧТЕНИЕ И ПРЕОБРАЗОВАНИЕ CSV
# =============================================================================

def read_rows(table: Table, raw: bytes) -> List[List[str]]:
    """Разбор CSV-файла таблицы на строки и поля."""
    text = _decode(raw)
    expected = len(table.columns)
    rows = []
    pending = ""  # начало записи, в текстовом поле которой встретился перевод строки

    for line in text.split(table.row_terminator):
        line = line.rstrip("\r")
        if not pending and not line.strip():
            continue
        record = f"{pending}{table.row_terminator}{line}" if pending else line
        fields = record.split(table.field_terminator)

        if len(fields) < expected:
            # Запись продолжается на следующей строке файла
            pending = record
            continue
        if len(fields) > expected:
            raise ValueError(
                f"{table.source_name}: в записи {len(fields)} полей, в описании таблицы {expected} колонок"
            )
        rows.append(fields)
        pending = ""

    if pending:
        raise ValueError(f"{table.source_name}: файл обрывается на незавершённой записи")
    return rows


def _is_number(values: List[str], cast: type) -> bool:
    try:
        for value in values:
            cast(value)
    except ValueError:
        return False
    return True


def convert_rows(table: Table, rows: List[List[str]]) -> List[Tuple[Any, ...]]:
    """
    Приведение значений к типам SQLite.

    Пустое поле — NULL (для обязательных текстовых колонок — пустая строка).
    Даты приводятся к ISO-формату: `YYYY-MM-DD`, если во всей колонке нет времени,
    иначе `YYYY-MM-DD HH:MM:SS`. Время обрезается до секунд, а у строк фиксированной
    длины (nchar) убираются хвостовые пробелы.
    """
    converters = []
    for index, column in enumerate(table.columns):
        if column.skip:
            continue
        values = [row[index] for row in rows if row[index] != ""]

        if column.source_type == "computed":
            # Тип вычисляемой колонки определяем по значениям
            if _is_number(values, int):
                column.sqlite_type = "INTEGER"
            elif _is_number(values, float):
                column.sqlite_type = "REAL"

        if column.sqlite_type == "INTEGER":
            convert = int
        elif column.sqlite_type == "REAL":
            convert = float
        elif column.source_type in DATE_TYPES:
            date_only = all(value[10:] in ("", " 00:00:00", " 00:00:00.000") for value in values)
            length = 10 if date_only else 19
            convert = lambda value, length=length: value[:length]  # noqa: E731
        elif column.source_type == "time":
            convert = lambda value: value[:8]  # noqa: E731
        elif column.source_type in PADDED_TYPES:
            # В SQL Server хвостовые пробелы nchar при сравнении не учитываются, в SQLite — учитываются
            convert = str.rstrip
        else:
            convert = str

        empty = "" if column.not_null and column.sqlite_type == "TEXT" else None
        converters.append((index, convert, empty))

    return [
        tuple(empty if row[index] == "" else convert(row[index]) for index, convert, empty in converters)
        for row in rows
    ]


# =============================================================================
# СБОРКА SQLITE
# =============================================================================

def _create_table_sql(table: Table, tables: Dict[str, Table], foreign_keys: List[ForeignKey]) -> str:
    """DDL таблицы SQLite с первичным и внешними ключами."""
    loaded = {column.name for column in table.loaded_columns}
    lines = [
        f'"{column.name}" {column.sqlite_type}{" NOT NULL" if column.not_null else ""}'
        for column in table.loaded_columns
    ]
    if table.primary_key and set(table.primary_key) <= loaded:
        lines.append("PRIMARY KEY ({})".format(", ".join(f'"{name}"' for name in table.primary_key)))

    for key in foreign_keys:
        ref_table = tables.get(key.ref_table)
        if key.table != table.source_name or ref_table is None:
            continue
        if not set(key.columns) <= loaded:
            continue
        if not set(key.ref_columns) <= {column.name for column in ref_table.loaded_columns}:
            continue
        lines.append('FOREIGN KEY ({}) REFERENCES "{}" ({})'.format(
            ", ".join(f'"{name}"' for name in key.columns),
            ref_table.target_name,
            ", ".join(f'"{name}"' for name in key.ref_columns)
        ))

    return 'CREATE TABLE "{}" (\n    {}\n)'.format(table.target_name, ",\n    ".join(lines))


def build_sqlite(archive_path: Path, db_path: str) -> List[Table]:
    """
    Создание SQLite базы из архива (с перезаписью).

    Returns:
        Загруженные таблицы
    """
    with zipfile.ZipFile(archive_path) as archive:
        tables, foreign_keys = parse_install_script(_decode(archive.read(INSTALL_SCRIPT_NAME)))
        tables_by_name = {table.source_name: table for table in tables}

        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".db.part")
        tmp_path.unlink(missing_ok=True)

        conn = sqlite3.connect(tmp_path)
        total_rows = 0
        for table in tables:
            rows = convert_rows(table, read_rows(table, archive.read(table.csv_name)))
            conn.execute(_create_table_sql(table, tables_by_name, foreign_keys))
            placeholders = ", ".join("?" for _ in table.loaded_columns)
            conn.executemany(f'INSERT INTO "{table.target_name}" VALUES ({placeholders})', rows)
            total_rows += len(rows)
        conn.commit()

        # Ссылочная целостность: строк без родительской записи быть не должно
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            conn.close()
            raise RuntimeError(f"Нарушена ссылочная целостность: {violations[:5]} (всего {len(violations)})")

        declared_keys = sum(
            len(conn.execute(f'PRAGMA foreign_key_list("{table.target_name}")').fetchall())
            for table in tables
        )
        conn.execute("VACUUM")
        conn.close()
        tmp_path.replace(path)

    print(f"SQLite: {db_path}")
    print(f"  таблиц: {len(tables)}, строк: {total_rows}, проверено связей по внешним ключам: {declared_keys}")
    return tables


# =============================================================================
# ИНДЕКС ОПИСАНИЙ ТАБЛИЦ
# =============================================================================

def load_catalog(path: Path = CATALOG_PATH) -> Dict[str, str]:
    """Загрузка русских описаний таблиц: имя таблицы SQLite -> описание."""
    entries = json.loads(path.read_text(encoding="utf-8"))["tables"]
    return {entry["table_name"]: entry["description"] for entry in entries}


def build_index(tables: List[Table], catalog: Optional[Dict[str, str]] = None) -> int:
    """Построение индекса описаний таблиц в LanceDB."""
    catalog = catalog if catalog is not None else load_catalog()

    loaded = {table.target_name for table in tables}
    missing = sorted(loaded - set(catalog))
    unknown = sorted(set(catalog) - loaded)
    if missing or unknown:
        raise RuntimeError(
            f"Каталог описаний не совпадает с базой. Нет описаний: {missing}; "
            f"описаны, но не загружены: {unknown}"
        )

    descriptions = [
        {
            "table_name": table.target_name,
            "description": catalog[table.target_name],
            "columns": [column.name for column in table.loaded_columns],
        }
        for table in tables
    ]
    count = build_table_index(LANCEDB_PATH, LANCEDB_TABLE_NAME, descriptions)
    print(f"LanceDB: {LANCEDB_PATH}, таблица {LANCEDB_TABLE_NAME} (записей: {count})")
    return count


def main() -> None:
    archive_path = download_archive()
    tables = build_sqlite(archive_path, SQLITE_DB_PATH)
    build_index(tables)


if __name__ == "__main__":
    main()
