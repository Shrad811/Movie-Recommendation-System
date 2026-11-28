"""Poster Service for fetching and caching official TMDB movie posters."""

import concurrent.futures
import json
import logging
import os
import threading
import urllib.parse
from typing import Any, Callable, Dict, List, Optional
import requests

try:
    import streamlit as st
except ImportError:  # Allow CLI/headless usage without Streamlit installed
    st = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER_CACHE_FILE = os.path.join(PROJECT_ROOT, "poster_cache.json")
TMDB_MOVIE_URL = "https://api.themoviedb.org/3/movie"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# Thread-safe in-memory copy of the disk JSON cache
_CACHE_LOCK = threading.Lock()
_DISK_CACHE: Dict[str, str] = {}


def _cache_data_if_available(func: Callable[..., str]) -> Callable[..., str]:
    """Apply ``st.cache_data`` when Streamlit is available, otherwise act as a no-op."""
    if st is not None and hasattr(st, "cache_data"):
        return st.cache_data(show_spinner=False)(func)
    return func


def _load_disk_cache() -> None:
    """Load cached poster URLs from ``POSTER_CACHE_FILE`` safely."""
    with _CACHE_LOCK:
        if not os.path.exists(POSTER_CACHE_FILE):
            return
        try:
            if os.path.getsize(POSTER_CACHE_FILE) == 0:
                _DISK_CACHE.clear()
                return
            with open(POSTER_CACHE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                _DISK_CACHE.clear()
                _DISK_CACHE.update(loaded)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            logger.debug("Could not load poster cache: %s", exc)
            _DISK_CACHE.clear()


def _save_disk_cache() -> None:
    """Atomically persist the in-memory poster cache to ``POSTER_CACHE_FILE``."""
    with _CACHE_LOCK:
        try:
            temp_file = f"{POSTER_CACHE_FILE}.tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(_DISK_CACHE, f, indent=2, ensure_ascii=False)
            os.replace(temp_file, POSTER_CACHE_FILE)
        except OSError as exc:
            logger.debug("Could not save poster cache: %s", exc)


# Initialize disk cache once on module import
_load_disk_cache()


def get_tmdb_api_key() -> str:
    """Retrieve the TMDB API key from Streamlit secrets, ``.env``, or environment variables."""
    if st is not None:
        try:
            if hasattr(st, "secrets") and "TMDB_API_KEY" in st.secrets:
                key = str(st.secrets["TMDB_API_KEY"]).strip()
                if key:
                    return key
        except Exception:
            pass

    try:
        from dotenv import load_dotenv

        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    except Exception:
        pass

    return os.getenv("TMDB_API_KEY", "").strip()


def is_api_key_configured() -> bool:
    """Return ``True`` if a non-empty TMDB API key is configured."""
    return bool(get_tmdb_api_key())


def get_placeholder_url(title: str = "") -> str:
    """Generate a dark-themed placeholder poster URL for movies without TMDB artwork."""
    clean_title = title.strip() if title and title.strip() else "No Poster"
    encoded_text = urllib.parse.quote(clean_title)
    return f"https://placehold.co/500x750/1e1e2e/ffffff?text={encoded_text}"


def _fetch_poster_from_tmdb(movie_id: int, api_key: str) -> Optional[str]:
    """Query the TMDB movie endpoint and return the ``w500`` poster URL if present."""
    try:
        endpoint = f"{TMDB_MOVIE_URL}/{movie_id}"
        resp = requests.get(endpoint, params={"api_key": api_key}, timeout=4)
        if resp.status_code == 200:
            poster_path = resp.json().get("poster_path")
            if poster_path:
                return f"{TMDB_IMAGE_BASE}{poster_path}"
    except Exception as exc:
        logger.debug("TMDB poster lookup failed for movie_id=%s: %s", movie_id, exc)
    return None


@_cache_data_if_available
def get_poster_url(movie_id: int, title: str = "") -> str:
    """Return the official TMDB poster URL with memory + disk caching, or a placeholder."""
    key = str(movie_id)

    with _CACHE_LOCK:
        cached = _DISK_CACHE.get(key)
        if cached:
            return cached

    api_key = get_tmdb_api_key()
    if not api_key:
        return get_placeholder_url(title)

    poster_url = _fetch_poster_from_tmdb(movie_id, api_key)
    if poster_url:
        with _CACHE_LOCK:
            _DISK_CACHE[key] = poster_url
        _save_disk_cache()
        return poster_url

    return get_placeholder_url(title)


def prefetch_posters(movies: List[Dict[str, Any]], max_workers: int = 8) -> None:
    """Concurrently prefetch uncached TMDB posters for a batch of movie dictionaries."""
    if not movies:
        return
    api_key = get_tmdb_api_key()
    if not api_key:
        return

    with _CACHE_LOCK:
        missing_ids = [
            int(m["id"])
            for m in movies
            if "id" in m and str(m["id"]) not in _DISK_CACHE
        ]

    # Deduplicate while preserving order
    missing_ids = list(dict.fromkeys(missing_ids))
    if not missing_ids:
        return

    fetched: Dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_id = {
            executor.submit(_fetch_poster_from_tmdb, mid, api_key): mid
            for mid in missing_ids
        }
        for future in concurrent.futures.as_completed(future_to_id):
            mid = future_to_id[future]
            try:
                url = future.result()
                if url:
                    fetched[str(mid)] = url
            except Exception as exc:
                logger.debug("Prefetch worker error for movie_id=%s: %s", mid, exc)

    if fetched:
        with _CACHE_LOCK:
            _DISK_CACHE.update(fetched)
        _save_disk_cache()
