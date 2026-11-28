"""Poster Service for fetching and caching official TMDB movie posters."""

import concurrent.futures
import json
import os
import threading
import urllib.parse
from typing import Any, Dict, List, Optional
import requests
import streamlit as st

# Path configuration
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER_CACHE_FILE = os.path.join(PROJECT_ROOT, "poster_cache.json")
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# Thread-safe in-memory copy of disk cache
_CACHE_LOCK = threading.Lock()
_DISK_CACHE: Dict[str, str] = {}


def _load_disk_cache() -> None:
    """Load poster cache from JSON file safely."""
    with _CACHE_LOCK:
        if os.path.exists(POSTER_CACHE_FILE):
            try:
                if os.path.getsize(POSTER_CACHE_FILE) == 0:
                    _DISK_CACHE.clear()
                    return
                with open(POSTER_CACHE_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        _DISK_CACHE.clear()
                        _DISK_CACHE.update(loaded)
            except Exception:
                _DISK_CACHE.clear()


def _save_disk_cache() -> None:
    """Save in-memory cache to JSON file atomically and thread-safely."""
    with _CACHE_LOCK:
        try:
            temp_file = POSTER_CACHE_FILE + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(_DISK_CACHE, f, indent=2, ensure_ascii=False)
            os.replace(temp_file, POSTER_CACHE_FILE)
        except Exception:
            pass


# Initialize disk cache on module load
_load_disk_cache()


def get_tmdb_api_key() -> str:
    """Retrieve TMDB API key from Streamlit secrets, .env file, or environment variable."""
    # 1. Try Streamlit secrets first
    try:
        if hasattr(st, "secrets") and "TMDB_API_KEY" in st.secrets:
            key = str(st.secrets["TMDB_API_KEY"]).strip()
            if key:
                return key
    except Exception:
        pass

    # 2. Try python-dotenv
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    except Exception:
        pass

    # 3. Try OS environment variable
    key = os.getenv("TMDB_API_KEY", "").strip()
    if key:
        return key

    return ""


def is_api_key_configured() -> bool:
    """Check if a valid TMDB API key is configured."""
    return bool(get_tmdb_api_key())


def get_placeholder_url(title: str = "") -> str:
    """Generate a clean dark-themed placeholder image URL."""
    clean_title = title.strip() if title and title.strip() else "No Poster"
    encoded_text = urllib.parse.quote(clean_title)
    return f"https://placehold.co/500x750/1e1e2e/ffffff?text={encoded_text}"


def _fetch_poster_from_tmdb(movie_id: int, api_key: str) -> Optional[str]:
    """Fetch poster URL from TMDB API without modifying cache directly."""
    try:
        endpoint = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
        resp = requests.get(endpoint, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            poster_path = data.get("poster_path")
            if poster_path:
                return f"{TMDB_IMAGE_BASE}{poster_path}"
    except Exception:
        pass
    return None


@st.cache_data(show_spinner=False)
def get_poster_url(movie_id: int, title: str = "") -> str:
    """Fetch official TMDB poster URL with two-layer (Streamlit memory + disk JSON) caching."""
    key = str(movie_id)

    # 1. Check disk cache first (thread-safe)
    with _CACHE_LOCK:
        cached = _DISK_CACHE.get(key)
        if cached:
            return cached

    api_key = get_tmdb_api_key()
    if not api_key:
        return get_placeholder_url(title)

    # 2. Query TMDB API
    poster_url = _fetch_poster_from_tmdb(movie_id, api_key)
    if poster_url:
        with _CACHE_LOCK:
            _DISK_CACHE[key] = poster_url
        _save_disk_cache()
        return poster_url

    # 3. Fallback placeholder
    return get_placeholder_url(title)


def prefetch_posters(movies: List[Dict[str, Any]], max_workers: int = 8) -> None:
    """Concurrently prefetch uncached TMDB posters for a list of movies."""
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

    # Deduplicate preserving order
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
            except Exception:
                pass

    if fetched:
        with _CACHE_LOCK:
            _DISK_CACHE.update(fetched)
        _save_disk_cache()
