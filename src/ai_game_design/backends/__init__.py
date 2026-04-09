"""backends/__init__.py — Convenience re-exports for the backends package."""
from ai_game_design.backends.base import GenerationBackend
from ai_game_design.backends.registry import (
    backend_names,
    get_backend,
    list_available_backends,
    create_backend_for_request,
)

__all__ = [
    "GenerationBackend",
    "backend_names",
    "get_backend",
    "list_available_backends",
    "create_backend_for_request",
]
