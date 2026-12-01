from functools import lru_cache

from fastapi import Request

from academic_kg.graph.base import GraphRepository
from academic_kg.graph.memory import MemoryGraphRepository


@lru_cache
def memory_repository() -> MemoryGraphRepository:
    """Return the process-local repository used by the offline default."""
    return MemoryGraphRepository()


def get_repository(request: Request) -> GraphRepository:
    return request.app.state.repository
