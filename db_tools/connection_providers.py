"""
Провайдеры соединений с базой данных.

SQLiteThreadLocalProvider выдаёт каждому потоку собственное соединение,
что позволяет безопасно выполнять SQL запросы параллельно.
"""

import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List


class ConnectionProvider(ABC):
    """Интерфейс провайдера соединений."""

    @abstractmethod
    def get_connection(self) -> sqlite3.Connection:
        """Получение соединения для текущего потока."""

    @abstractmethod
    def close_current(self) -> None:
        """Закрытие соединения текущего потока."""

    @abstractmethod
    def close_all(self) -> None:
        """Закрытие всех соединений."""


class SQLiteThreadLocalProvider(ConnectionProvider):
    """Провайдер SQLite: одно соединение только для чтения на поток."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._local = threading.local()
        self._lock = threading.Lock()
        self._connections: List[sqlite3.Connection] = []

    def get_connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "connection", None)
        if conn is None:
            # Режим только для чтения: файл не создаётся и не изменяется
            uri = f"{Path(self.db_path).resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._local.connection = conn
            with self._lock:
                self._connections.append(conn)
        return conn

    def close_current(self) -> None:
        conn = getattr(self._local, "connection", None)
        if conn is not None:
            conn.close()
            self._local.connection = None
            with self._lock:
                if conn in self._connections:
                    self._connections.remove(conn)

    def close_all(self) -> None:
        with self._lock:
            for conn in self._connections:
                conn.close()
            self._connections.clear()
        self._local = threading.local()
