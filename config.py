"""
Единый конфигурационный модуль проекта.

Настройки LLM и эмбеддингов читаются из переменных окружения (.env).
"""

import os

from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# LLM (OpenAI-совместимый API)
# =============================================================================

BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.getenv("LLM_API_KEY", "EMPTY")
MODEL = os.getenv("LLM_MODEL", "")

# =============================================================================
# ЭМБЕДДИНГИ (для поиска таблиц)
# =============================================================================

# Если EMBEDDING_MODEL не задан, используется локальный хеш-эмбеддер (мок).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "") or BASE_URL
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "") or API_KEY
