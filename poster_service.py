"""Top-level re-export for poster_service."""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.poster_service import (
    get_poster_url,
    get_placeholder_url,
    get_tmdb_api_key,
    is_api_key_configured,
    prefetch_posters,
    POSTER_CACHE_FILE,
)

__all__ = [
    "get_poster_url",
    "get_placeholder_url",
    "get_tmdb_api_key",
    "is_api_key_configured",
    "prefetch_posters",
    "POSTER_CACHE_FILE",
]
