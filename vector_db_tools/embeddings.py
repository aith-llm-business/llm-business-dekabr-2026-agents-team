"""
Эмбеддеры для векторного поиска.

- OpenAIEmbedder: эмбеддинги через OpenAI-совместимый API (если задан EMBEDDING_MODEL).
- HashingEmbedder: локальный мок без модели и сети (хеширование символьных n-грамм).

Индекс и поисковые запросы должны использовать один и тот же эмбеддер.
"""

import math
import re
import zlib
from typing import List, Protocol

from config import EMBEDDING_API_KEY, EMBEDDING_BASE_URL, EMBEDDING_MODEL


class Embedder(Protocol):
    """Интерфейс эмбеддера."""

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Получение векторов для списка текстов."""
        ...


class HashingEmbedder:
    """Простой детерминированный эмбеддер на хешах символьных n-грамм."""

    def __init__(self, dim: int = 256, ngram: int = 3):
        self.dim = dim
        self.ngram = ngram

    def _embed_one(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f" {word} "
            for i in range(max(1, len(padded) - self.ngram + 1)):
                bucket = zlib.crc32(padded[i:i + self.ngram].encode("utf-8")) % self.dim
                vector[bucket] += 1.0

        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0:
            # Нулевой вектор недопустим для косинусной метрики
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(text) for text in texts]


class OpenAIEmbedder:
    """Эмбеддер через OpenAI-совместимый API."""

    def __init__(
        self,
        model: str = EMBEDDING_MODEL,
        base_url: str = EMBEDDING_BASE_URL,
        api_key: str = EMBEDDING_API_KEY
    ):
        import openai

        self.model = model
        self._client = openai.Client(base_url=base_url, api_key=api_key)

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = self._client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]


def get_embedder() -> Embedder:
    """Эмбеддер по умолчанию: API, если задан EMBEDDING_MODEL, иначе локальный мок."""
    if EMBEDDING_MODEL:
        return OpenAIEmbedder()
    return HashingEmbedder()
