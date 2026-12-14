# baseline_memory_new_tools

Базовый агент с памятью + инструменты поиска по неструктурированным документам.
Поиск идёт через внешний сервис-обёртку над OpenSearch (`POST v2/search`); моков для него в проекте нет.

## Инструменты

| Инструмент | Индекс (настройка) | Что возвращает |
|---|---|---|
| `search_best_practices` | `OPENSEARCH_INDEX_BEST_PRACTICES` | фрагменты внешних отчётов |
| `search_meeting_summaries` | `OPENSEARCH_INDEX_MEETING_SUMMARIES` | саммари внутренних встреч |
| `search_strategic_documents` | `OPENSEARCH_INDEX_DOCUMENT_SUMMARIES` | шаг 1: саммари документов и их заголовки |
| `fetch_relevant_chunks` | `OPENSEARCH_INDEX_DOCUMENT_CHUNKS` | шаг 2: релевантные запросу фрагменты документа по заголовку |

Поиск документа и добор фрагментов разнесены, чтобы полный текст документов не попадал в контекст агента. Каждый фрагмент в выдаче усекается до `OPENSEARCH_CHUNK_CHAR_CAP` символов.

## Настройка

В `.env`: `OPENSEARCH_SEARCH_URL` (обязательно), `OPENSEARCH_TIMEOUT` и при необходимости имена индексов `OPENSEARCH_INDEX_*`. Остальные параметры — в `config.py` пакета.

Без `OPENSEARCH_SEARCH_URL` инструменты поиска по документам возвращают агенту ошибку; работа с таблицами остаётся доступной.
