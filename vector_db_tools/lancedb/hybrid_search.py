"""
Гибридный поиск в LanceDB: векторный + полнотекстовый.

Итоговая релевантность — взвешенная сумма нормированных оценок:
score = vector_weight * vector_score + (1 - vector_weight) * text_score
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import lancedb

from vector_db_tools.embeddings import Embedder, get_embedder

# Служебные колонки, которые не попадают в метаданные результата
_SERVICE_COLUMNS = {"id", "text", "vector", "_distance", "_score"}


@dataclass
class SearchResult:
    """Результат поиска."""

    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class HybridSearch:
    """Гибридный поиск по таблице LanceDB с колонками id, text, vector."""

    def __init__(
        self,
        db_path: str,
        table_name: str,
        embedder: Optional[Embedder] = None
    ):
        self.db_path = db_path
        self.table_name = table_name
        self._embedder = embedder or get_embedder()
        self._table = lancedb.connect(db_path).open_table(table_name)

    def _vector_rows(self, query: str, limit: int) -> List[Dict[str, Any]]:
        vector = self._embedder.embed([query])[0]
        return (
            self._table.search(vector, vector_column_name="vector")
            .distance_type("cosine")
            .limit(limit)
            .to_list()
        )

    def _text_rows(self, query: str, limit: int) -> List[Dict[str, Any]]:
        try:
            return self._table.search(query, query_type="fts").limit(limit).to_list()
        except Exception:
            # Нет полнотекстового индекса — остаётся только векторный поиск
            return []

    def hybrid_search(
        self,
        query: str,
        k: int = 5,
        vector_weight: float = 0.7
    ) -> List[SearchResult]:
        """
        Гибридный поиск.

        Args:
            query: Поисковый запрос
            k: Количество результатов
            vector_weight: Вес векторного поиска (0-1)

        Returns:
            Список результатов по убыванию релевантности
        """
        if not query or not query.strip():
            return []

        k = max(1, int(k))
        vector_weight = min(1.0, max(0.0, float(vector_weight)))
        pool = max(k * 4, 20)

        rows: Dict[str, Dict[str, Any]] = {}
        vector_scores: Dict[str, float] = {}
        text_scores: Dict[str, float] = {}

        for row in self._vector_rows(query, pool):
            rows[row["id"]] = row
            # Косинусное расстояние -> сходство в диапазоне 0-1
            vector_scores[row["id"]] = max(0.0, 1.0 - float(row["_distance"]))

        text_rows = self._text_rows(query, pool)
        max_text_score = max((float(row["_score"]) for row in text_rows), default=0.0)
        for row in text_rows:
            rows.setdefault(row["id"], row)
            if max_text_score > 0:
                text_scores[row["id"]] = float(row["_score"]) / max_text_score

        results = []
        for row_id, row in rows.items():
            score = (
                vector_weight * vector_scores.get(row_id, 0.0)
                + (1.0 - vector_weight) * text_scores.get(row_id, 0.0)
            )
            metadata = {key: value for key, value in row.items() if key not in _SERVICE_COLUMNS}
            results.append(SearchResult(text=row["text"], score=score, metadata=metadata))

        results.sort(key=lambda result: result.score, reverse=True)
        return results[:k]
