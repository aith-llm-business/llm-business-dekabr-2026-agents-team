"""
Инструменты DataAnalyst для поиска по неструктурированным индексам OpenSearch.

Поверх единого сервиса-обёртки (POST v2/search) предоставляет агенту четыре
доменных инструмента над 4 индексами:

  - search_best_practices       → индекс лучших практик (bge)
  - search_meeting_summaries    → индекс саммари встреч (bge)
  - search_strategic_documents  → индекс саммари документов (qwen); ШАГ 1 (discovery):
                                  саммари документов + заголовок, без полного текста
  - fetch_relevant_chunks       → индекс чанков документов (qwen); ШАГ 2 (drill-down):
                                  топ-k релевантных чанков документа(ов) по заголовку

Выбор эмбеддера, технические параметры поиска и синтаксис фильтров инкапсулированы
здесь — агент оперирует только доменными параметрами. Discovery и drill-down
разнесены ради контроля контекста агента (см. README пакета). Имена индексов задаются
в конфигурации пакета.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import requests

from agents.baseline_memory_new_tools.config import (
    OPENSEARCH_SEARCH_URL,
    OPENSEARCH_TIMEOUT,
    OPENSEARCH_BASE_SEARCH_K,
    OPENSEARCH_BASE_RERANK_K,
    OPENSEARCH_DEFAULT_SEARCH_MODE,
    OPENSEARCH_RERANKER,
    OPENSEARCH_RELEVANT_CHUNKS_K,
    OPENSEARCH_CHUNK_CHAR_CAP,
    OPENSEARCH_INDEX_BEST_PRACTICES,
    OPENSEARCH_INDEX_MEETING_SUMMARIES,
    OPENSEARCH_INDEX_DOCUMENT_SUMMARIES,
    OPENSEARCH_INDEX_DOCUMENT_CHUNKS,
)

# =============================================================================
# РЕЕСТР ИНДЕКСОВ
# =============================================================================

# Имена индексов
INDEX_BEST_PRACTICES = OPENSEARCH_INDEX_BEST_PRACTICES
INDEX_MEETING_SUMMARIES = OPENSEARCH_INDEX_MEETING_SUMMARIES
INDEX_DOCUMENT_SUMMARIES = OPENSEARCH_INDEX_DOCUMENT_SUMMARIES
INDEX_DOCUMENT_CHUNKS = OPENSEARCH_INDEX_DOCUMENT_CHUNKS

# Эмбеддеры
EMBEDDER_BGE = "bge"
EMBEDDER_QWEN = "qwen"

# Эмбеддер обязан совпадать с индексом (1024 vs 4096 dim), иначе сервис вернёт
# ошибку размерности. Маппинг — единственный источник истины.
INDEX_EMBEDDER: Dict[str, str] = {
    INDEX_BEST_PRACTICES: EMBEDDER_BGE,
    INDEX_MEETING_SUMMARIES: EMBEDDER_BGE,
    INDEX_DOCUMENT_SUMMARIES: EMBEDDER_QWEN,
    INDEX_DOCUMENT_CHUNKS: EMBEDDER_QWEN,
}

# Допустимые фильтр-поля по индексам (для построения opensearch_filters).
# Значение — кортеж допустимых операторов (для документации/валидации).
INDEX_FILTER_FIELDS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    INDEX_BEST_PRACTICES: {
        "metadata.folder": ("term", "terms", "prefix", "wildcard"),
        "metadata.filename": ("term", "terms", "prefix", "wildcard"),
        "metadata.source_document": ("term", "terms", "prefix", "wildcard"),
        "metadata.s3_path": ("term", "prefix"),
        "metadata.chunk": ("term", "terms", "range"),
    },
    INDEX_MEETING_SUMMARIES: {
        "date_str": ("range", "term"),
        "event_type.keyword": ("term", "terms", "prefix", "wildcard"),
        "file_id.keyword": ("term", "terms"),
        "filename.keyword": ("term", "terms", "prefix", "wildcard"),
        "other_file_info.keyword": ("term", "terms"),
        "metadata.folder": ("term", "terms"),
    },
    INDEX_DOCUMENT_SUMMARIES: {
        "entity_id.keyword": ("term", "terms"),
        "entity_type": ("term",),
        "sub_entity": ("term",),
        "event_type": ("term", "terms"),
        "event_date": ("range", "term"),
        "created_at": ("range", "term"),
    },
    INDEX_DOCUMENT_CHUNKS: {
        "entity_id.keyword": ("term", "terms"),
        "chunk_num": ("term", "terms"),
        "entity_type": ("term",),
        "sub_entity": ("term",),
        "event_type": ("term", "terms"),
        "event_date": ("range", "term"),
    },
}


# =============================================================================
# КЛАССЫ ДАННЫХ
# =============================================================================

@dataclass
class OSChunk:
    """Нормализованный результат поиска по индексу OpenSearch."""

    content: str
    score: float
    document_id: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "score": self.score,
            "document_id": self.document_id,
            "meta": self.meta,
        }


# =============================================================================
# КЛИЕНТ СЕРВИСА-ОБЁРТКИ
# =============================================================================

class OpenSearchClient:
    """
    Тонкая обёртка над сервисом v2/search.

    Отвечает за: выбор эмбеддера по индексу, дефолты технических параметров,
    HTTP-вызов и нормализацию разнородной формы ответа в список OSChunk.
    """

    def __init__(
        self,
        url: str = OPENSEARCH_SEARCH_URL,
        timeout: int = OPENSEARCH_TIMEOUT,
    ):
        self.url = url
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json"}

    def search(
        self,
        collection_name: str,
        query: str,
        filters: Optional[List[Dict[str, Any]]] = None,
        base_search_k: int = OPENSEARCH_BASE_SEARCH_K,
        base_rerank_k: int = OPENSEARCH_BASE_RERANK_K,
        search_mode: str = OPENSEARCH_DEFAULT_SEARCH_MODE,
        use_rerank: bool = False,
        use_snippets: bool = False,
    ) -> List[OSChunk]:
        """
        Выполнить поиск по индексу и вернуть нормализованные чанки.

        Эмбеддер выбирается автоматически по collection_name.
        """
        if not self.url:
            raise RuntimeError(
                "OPENSEARCH_SEARCH_URL не задан. Укажите его в .env."
            )

        embedder = INDEX_EMBEDDER.get(collection_name)
        if embedder is None:
            raise ValueError(f"Неизвестный индекс: {collection_name}")

        payload: Dict[str, Any] = {
            "query": query,
            "collection_name": collection_name,
            "base_search_k": base_search_k,
            "base_rerank_k": base_rerank_k,
            "use_rerank": use_rerank,
            "use_snippets": use_snippets,
            "embedder": embedder,
            "reranker": OPENSEARCH_RERANKER,
            "search_mode": search_mode,
        }
        if filters:
            payload["opensearch_filters"] = filters

        response = requests.post(
            self.url, headers=self.headers, json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        data = response.json()

        return [self._normalize(doc) for doc in data.get("documents", [])]

    @staticmethod
    def _normalize(doc: Dict[str, Any]) -> OSChunk:
        """
        Привести документ ответа к OSChunk.

        Поддерживает обе формы chunk:
          - {content, metadata:{...}, ...}  (лучшие практики / саммари встреч)
          - плоские поля {content, entity_id, ...}  (саммари и чанки документов)
        """
        chunk = doc.get("chunk", {}) or {}
        content = chunk.get("content", "") or ""

        # meta — всё, кроме служебных полей; вложенный metadata разворачиваем наверх
        meta: Dict[str, Any] = {}
        for key, value in chunk.items():
            if key in ("content", "embedding"):
                continue
            if key == "metadata" and isinstance(value, dict):
                for mk, mv in value.items():
                    meta.setdefault(mk, mv)
            else:
                meta[key] = value

        return OSChunk(
            content=content,
            score=float(doc.get("score", 0.0) or 0.0),
            document_id=str(doc.get("document_id", "")),
            meta=meta,
        )


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ПОСТРОЕНИЯ ФИЛЬТРОВ
# =============================================================================

def _term(field_name: str, value: Any) -> Dict[str, Any]:
    return {"term": {field_name: value}}


def _terms(field_name: str, values: List[Any]) -> Dict[str, Any]:
    return {"terms": {field_name: values}}


def _date_range(field_name: str, date_from: Optional[str], date_to: Optional[str]) -> Optional[Dict[str, Any]]:
    bounds: Dict[str, str] = {}
    if date_from:
        bounds["gte"] = date_from
    if date_to:
        bounds["lte"] = date_to
    if not bounds:
        return None
    return {"range": {field_name: bounds}}


def _chunk_num_as_int(value: Any) -> int:
    """chunk_num имеет тип keyword — приводим к int для сортировки."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _truncate(text: str, cap: int = OPENSEARCH_CHUNK_CHAR_CAP) -> str:
    """
    Усечь текст до cap символов, пометив усечение.

    Защита контекста агента от аномально длинных чанков. Метка явная, чтобы модель
    понимала: контент обрезан, и при необходимости можно дозапросить документ.
    """
    if cap <= 0 or len(text) <= cap:
        return text
    return text[:cap] + f"\n…[усечено: +{len(text) - cap} симв.]"


def _format_chunks_output(
    header: str,
    chunks: List[OSChunk],
    fields: List[str],
    char_cap: int = OPENSEARCH_CHUNK_CHAR_CAP,
) -> str:
    """Сформировать текстовую выдачу для агента (с усечением длинных чанков)."""
    if not chunks:
        return f"{header}: ничего не найдено. Попробуйте переформулировать запрос или ослабить фильтры."

    lines = [f"{header} (найдено: {len(chunks)}):\n"]
    for i, ch in enumerate(chunks, 1):
        lines.append(f"--- Результат {i} (score={ch.score:.3f}) ---")
        for f in fields:
            if f in ch.meta and ch.meta[f] not in (None, ""):
                lines.append(f"{f}: {ch.meta[f]}")
        lines.append(_truncate(ch.content, char_cap))
        lines.append("")
    return "\n".join(lines)


# =============================================================================
# ИНСТРУМЕНТЫ
# =============================================================================

class SearchBestPracticesTool:
    """Поиск по внешним лучшим практикам."""

    def __init__(self, client: Optional[OpenSearchClient] = None):
        self.client = client or OpenSearchClient()

    def run(
        self,
        query: str,
        top_k: int = 10,
        folder: Optional[str] = None,
        source_document: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        filters: List[Dict[str, Any]] = []
        if folder:
            filters.append(_term("metadata.folder", folder))
        if source_document:
            filters.append(_term("metadata.source_document", source_document))

        try:
            chunks = self.client.search(
                collection_name=INDEX_BEST_PRACTICES,
                query=query,
                filters=filters or None,
                base_rerank_k=top_k,
            )[:top_k]
        except Exception as e:
            return f"Ошибка поиска по лучшим практикам: {e}", []

        output = _format_chunks_output(
            "Лучшие практики", chunks, ["source_document", "folder", "chunk"]
        )
        sources = [
            {"index": INDEX_BEST_PRACTICES, "document": ch.meta.get("source_document", ch.document_id)}
            for ch in chunks
        ]
        return output, sources


class SearchMeetingSummariesTool:
    """Поиск по саммари внутренних встреч."""

    def __init__(self, client: Optional[OpenSearchClient] = None):
        self.client = client or OpenSearchClient()

    def run(
        self,
        query: str,
        top_k: int = 10,
        event_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        filters: List[Dict[str, Any]] = []
        if event_type:
            filters.append(_term("event_type.keyword", event_type))
        dr = _date_range("date_str", date_from, date_to)
        if dr:
            filters.append(dr)

        try:
            chunks = self.client.search(
                collection_name=INDEX_MEETING_SUMMARIES,
                query=query,
                filters=filters or None,
                base_rerank_k=top_k,
            )[:top_k]
        except Exception as e:
            return f"Ошибка поиска по саммари встреч: {e}", []

        output = _format_chunks_output(
            "Саммари встреч", chunks,
            ["date_str", "event_type", "filename", "other_file_info"],
        )
        sources = [
            {"index": INDEX_MEETING_SUMMARIES, "document": ch.meta.get("filename", ch.document_id)}
            for ch in chunks
        ]
        return output, sources


class SearchStrategicDocumentsTool:
    """
    Поиск по материалам/презентациям (индекс саммари документов).

    Возвращает ТОЛЬКО саммари найденных документов + их ЗАГОЛОВОК; полный текст
    НЕ собирается. За содержимым конкретного документа агент идёт отдельным
    инструментом fetch_relevant_chunks, передавая ЗАГОЛОВОК документа.

    Разнесение discovery и drill-down — ключевая мера против переполнения
    контекста агента: на этом шаге в окно попадают лишь компактные саммари, а не
    склейка всех чанков всех найденных документов.
    """

    def __init__(self, client: Optional[OpenSearchClient] = None):
        self.client = client or OpenSearchClient()

    def run(
        self,
        query: str,
        top_k_docs: int = 5,
        event_type: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        summary_filters: List[Dict[str, Any]] = []
        if event_type:
            summary_filters.append(_term("event_type", event_type))
        dr = _date_range("event_date", date_from, date_to)
        if dr:
            summary_filters.append(dr)

        try:
            summaries = self.client.search(
                collection_name=INDEX_DOCUMENT_SUMMARIES,
                query=query,
                filters=summary_filters or None,
                base_search_k=top_k_docs,
                base_rerank_k=top_k_docs,
            )[:top_k_docs]
        except Exception as e:
            return f"Ошибка поиска стратегических документов: {e}", []

        if not summaries:
            return (
                "Саммари презентаций: ничего не найдено. "
                "Попробуй переформулировать запрос или ослабить фильтры.",
                [],
            )

        lines = [
            f"Саммари материалов/презентаций (найдено: {len(summaries)}):\n"
        ]
        sources: List[Dict[str, Any]] = []

        for i, s in enumerate(summaries, 1):
            entity_id = s.meta.get("entity_id", "")
            title = s.meta.get("entity_title", "") or s.document_id
            event_date = s.meta.get("event_date", "")

            lines.append(f"=== Документ {i}: (entity_title=`{title}`) (score={s.score:.3f}) ===")
            if event_date:
                lines.append(f"event_date: {event_date}")
            lines.append("[Саммари]")
            lines.append(_truncate(s.content))
            lines.append("")
            # entity_id остаётся в sources для финальной атрибуции, но в текст
            # для агента не выводится — хэндлом служит заголовок.
            sources.append(
                {"index": INDEX_DOCUMENT_SUMMARIES, "document": title, "entity_id": entity_id}
            )

        return "\n".join(lines), sources


class FetchRelevantChunksTool:
    """
    Drill-down по материалам/презентациям: возвращает наиболее релевантные
    запросу чанки документа(ов) по их ЗАГОЛОВКУ.

    Агент передаёт entity_title из выдачи search_strategic_documents. Резолв
    заголовка в entity_id спрятан внутри инструмента.

    Если по заголовку находится несколько материалов, чанки добираются из всех
    и группируются в выдаче по материалу; при каждом материале показывается его
    дата (event_date), а материалы упорядочены от свежих к старым, чтобы агент
    видел наиболее актуальный. Если материалов больше 3 — берём только 3 и
    сообщаем об этом в выдаче.
    """

    MAX_DOCS = 3

    def __init__(self, client: Optional[OpenSearchClient] = None):
        self.client = client or OpenSearchClient()

    def run(
        self,
        entity_title: str,
        query: str,
        top_k: int = OPENSEARCH_RELEVANT_CHUNKS_K,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        if not entity_title:
            return (
                "Ошибка: не задан заголовок документа (entity_title). Сначала "
                "найди документ через search_strategic_documents и возьми его "
                "заголовок из поля «Документ».",
                [],
            )

        # --- Резолв заголовка → материалы-кандидаты (entity_id под капотом) ---
        try:
            docs = self._resolve_title(entity_title)
        except Exception as e:
            return f"Ошибка поиска документа по заголовку «{entity_title}»: {e}", []

        if not docs:
            return (
                f"Документ с заголовком «{entity_title}» не найден. Скопируй "
                "заголовок точно из выдачи search_strategic_documents или скорректируй "
                "query.",
                [],
            )

        # Сортируем материалы от свежих к старым (event_date), чтобы агент видел
        # наиболее актуальный материал первым.
        docs.sort(key=lambda d: d[2], reverse=True)

        # Лимит: не более MAX_DOCS материалов; об усечении сообщаем агенту.
        truncated = len(docs) > self.MAX_DOCS
        total_found = len(docs)
        docs = docs[: self.MAX_DOCS]

        # --- Один добор top_k чанков по всем материалам-кандидатам ---
        # top_k — общий бюджет фрагментов, а не на каждый документ. Чанки ищем
        # разом по всем entity_id, затем раскидываем по их материалам — общее
        # число фрагментов не расширяется при нескольких документах.
        entity_ids = [entity_id for entity_id, _, _ in docs]
        all_chunks = self._fetch_chunks(entity_ids, query, top_k)

        chunks_by_doc: Dict[str, List[OSChunk]] = {}
        for ch in all_chunks:
            chunks_by_doc.setdefault(ch.meta.get("entity_id", ""), []).append(ch)
        # Внутри каждого материала упорядочиваем по номеру чанка для читаемости.
        for doc_chunks in chunks_by_doc.values():
            doc_chunks.sort(key=lambda ch: _chunk_num_as_int(ch.meta.get("chunk_num")))

        out_blocks: List[str] = []
        sources: List[Dict[str, Any]] = []
        for entity_id, doc_title, event_date in docs:
            chunks = chunks_by_doc.get(entity_id, [])
            date_label = f", дата: {event_date}" if event_date else ""
            if not chunks:
                out_blocks.append(
                    f"=== {doc_title}{date_label} ===\n"
                    f"(по запросу «{query}» релевантных фрагментов не найдено)\n"
                )
                continue

            block = [f"=== {doc_title}{date_label} — {len(chunks)} фрагмент(ов) ==="]
            for ch in chunks:
                chunk_num = ch.meta.get("chunk_num", "?")
                block.append(f"--- Фрагмент №{chunk_num} (score={ch.score:.3f}) ---")
                block.append(_truncate(ch.content))
            out_blocks.append("\n".join(block) + "\n")
            sources.append(
                {
                    "index": INDEX_DOCUMENT_CHUNKS,
                    "document": doc_title,
                    "entity_id": entity_id,
                }
            )

        header = (
            f"Релевантные фрагменты по запросу «{query}» "
            f"(материалов: {len(docs)}):"
        )
        if truncated:
            header += (
                f"\nПо заголовку найдено {total_found} материалов — показаны "
                f"первые {self.MAX_DOCS} (самые свежие по дате). Уточни заголовок "
                "или дату, если нужен другой."
            )
        if len(docs) > 1:
            header += (
                "\nФрагменты сгруппированы по материалу (от свежих к старым). "
                "Используй те, что относятся к нужному."
            )
        return header + "\n\n" + "\n".join(out_blocks), sources

    def _resolve_title(self, title: str) -> List[Tuple[str, str, str]]:
        """
        Найти материалы-кандидаты по заголовку в summary-индексе.

        Возвращает список (entity_id, entity_title, event_date) уникальных
        материалов.
        """
        summaries = self.client.search(
            collection_name=INDEX_DOCUMENT_SUMMARIES,
            query=title,
            use_rerank=True,
        )

        docs: List[Tuple[str, str, str]] = []
        seen: set = set()
        for s in summaries:
            entity_id = s.meta.get("entity_id", "")
            if not entity_id or entity_id in seen:
                continue
            seen.add(entity_id)
            doc_title = s.meta.get("entity_title", "") or entity_id
            event_date = s.meta.get("event_date", "") or ""
            docs.append((entity_id, doc_title, event_date))
        return docs

    def _fetch_chunks(self, entity_ids: List[str], query: str, top_k: int) -> List[OSChunk]:
        """Добрать top_k релевантных query чанков по всем entity_ids разом."""
        return self.client.search(
            collection_name=INDEX_DOCUMENT_CHUNKS,
            query=query,
            filters=[_terms("entity_id.keyword", entity_ids)],
            base_search_k=top_k,
            base_rerank_k=top_k,
            use_rerank=True,
        )[:top_k]


# =============================================================================
# ФАБРИКА И СХЕМЫ
# =============================================================================

def create_opensearch_tools(
    client: Optional[OpenSearchClient] = None,
) -> Tuple[
    SearchBestPracticesTool,
    SearchMeetingSummariesTool,
    SearchStrategicDocumentsTool,
    FetchRelevantChunksTool,
]:
    """Создать экземпляры доменных инструментов на общем клиенте."""
    client = client or OpenSearchClient()
    return (
        SearchBestPracticesTool(client),
        SearchMeetingSummariesTool(client),
        SearchStrategicDocumentsTool(client),
        FetchRelevantChunksTool(client),
    )


def get_opensearch_tools_schema() -> List[Dict[str, Any]]:
    """Схемы четырёх доменных инструментов для function calling (формат OpenAI)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_best_practices",
                "description": (
                    "ВНЕШНИЕ источники: лучшие практики, бенчмарки и отраслевые "
                    "отчёты консалтинговых компаний и международных организаций. "
                    "Бери для вопросов про мировой/чужой опыт, рыночные "
                    "исследования, тренды и стандартные фреймворки — всё, что НЕ "
                    "создано внутри компании. Учти: контент в основном на английском "
                    "(точный русский термин может не находиться — это не значит, "
                    "что данных нет), а фильтров по дате или типу события здесь нет. "
                    "Итогов встреч и презентаций самой компании тут нет — для них "
                    "search_meeting_summaries и search_strategic_documents. "
                    "Возвращает фрагменты отчётов с указанием исходного PDF."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Поисковый запрос по сути нужной практики, бенчмарка или метрики. Контент преимущественно англоязычный, поэтому ключевые термины полезно формулировать и по-английски (напр. export diversification, RegTech, cloud migration)."},
                        "top_k": {"type": "integer", "description": "Сколько фрагментов отчётов вернуть (по умолчанию 10).", "default": 10},
                        "folder": {"type": "string", "description": "Сузить до одной коллекции отчётов по теме или источнику. Задавай, только когда нужная подборка точно известна; иначе оставь пустым — лишний фильтр может отсечь релевантное."},
                        "source_document": {"type": "string", "description": "Искать внутри одного PDF по точному имени файла (напр. annual-report-2024.pdf). Применяй, когда нужный отчёт уже известен."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_meeting_summaries",
                "description": (
                    "ВНУТРЕННИЕ встречи компании в виде кратких саммари записей: "
                    "совещания руководства, рабочие встречи, стратегические сессии "
                    "(суммаризированные автопротоколы — участники, ключевые тезисы, "
                    "цифры, решения). Бери, когда нужны итоги, принятые решения, "
                    "обсуждавшиеся темы и «история вопроса» внутри компании. Это "
                    "сжатые саммари самих встреч, а НЕ полный текст и НЕ "
                    "презентационные материалы к ним — за деталями, цифрами и "
                    "слайдами иди в search_strategic_documents, за внешним опытом — "
                    "в search_best_practices. Можно сузить по типу встречи и "
                    "периоду самого события."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Поисковый запрос по теме встречи, обсуждавшемуся вопросу, решению или участникам."},
                        "top_k": {"type": "integer", "description": "Сколько саммари встреч вернуть (по умолчанию 10).", "default": 10},
                        "event_type": {"type": "string", "description": "Тип встречи. Задавай, только когда тип явно важен; иначе оставь пустым, чтобы охватить все типы."},
                        "date_from": {"type": "string", "description": "Нижняя граница периода по дате самой встречи, ISO-дата (напр. 2024-01-01). Фильтрует по дате события, а не по дате загрузки в индекс."},
                        "date_to": {"type": "string", "description": "Верхняя граница периода по дате самой встречи, ISO-дата (напр. 2024-12-31). Используй в паре с date_from."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_strategic_documents",
                "description": (
                    "САММАРИ ВНУТРЕННИХ материалов и презентаций встреч компании. "
                    "Находит релевантные документы и возвращает их КРАТКИЕ САММАРИ и "
                    "ЗАГОЛОВКИ. Здесь лежат сами документы-"
                    "материалы ко встречам, а не краткие протоколы встреч. Используй, "
                    "чтобы понять детали презентованных материалов по какой-либо теме/команде/подразделению. "
                    "Когда саммари мало и нужны детали/цифры из конкретного документа — "
                    "вызови fetch_relevant_chunks. Для "
                    "быстрых итогов встреч хватит search_meeting_summaries."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Поисковый запрос по нужному документу, теме, показателю или названию проекта."},
                        "top_k_docs": {"type": "integer", "description": "Сколько документов найти (по умолчанию 5). Увеличивай осторожно — большие значения раздувают контекст.", "default": 5},
                        "event_type": {"type": "string", "description": "Тип события для сужения выдачи. Задавай, только когда тип явно важен; иначе оставь пустым."},
                        "date_from": {"type": "string", "description": "Нижняя граница периода по дате события документа, ISO-дата (напр. 2024-01-01). Фильтрует по дате события, а не по дате загрузки в индекс."},
                        "date_to": {"type": "string", "description": "Верхняя граница периода по дате события документа, ISO-дата (напр. 2024-12-31). Используй в паре с date_from."},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch_relevant_chunks",
                "description": (
                    "Возвращает подходящие по запросу фрагменты конкретного "
                    "документа (презентации) по его ЗАГОЛОВКУ — "
                    "конкретные цифры, формулировки, слайды. Если используешь, вызывай "
                    "ТОЛЬКО ПОСЛЕ search_strategic_documents, когда саммари недостаточно. "
                    "Заголовок (entity_title) копируй точно из поля «Документ» в "
                    "выдаче search_strategic_documents — не сокращай и не "
                    "перефразируй. Если по заголовку найдётся несколько похожих "
                    "документов, инструмент вернёт фрагменты из каждого, сгруппированные "
                    "по документу с указанием даты — выбери нужный. Возвращает не "
                    "весь документ целиком, а top_k самых релевантных кусков, "
                    "поэтому формулируй query прицельно (показатель, проект, "
                    "раздел). Нужно больше деталей — увеличь top_k или уточни query."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "entity_title": {"type": "string", "description": "Заголовок документа, скопированный точно из поля «Документ» в выдаче search_strategic_documents (напр. «Отчёт о результатах за 4 квартал 2024»)."},
                        "query": {"type": "string", "description": "Что именно искать внутри документа: показатель, проект, раздел, формулировка. Чем прицельнее, тем релевантнее фрагменты."},
                        "top_k": {"type": "integer", "description": "Сколько самых релевантных фрагментов вернуть (по умолчанию 5). Увеличивай осторожно — большие значения раздувают контекст.", "default": 5},
                    },
                    "required": ["entity_title", "query"],
                },
            },
        },
    ]
