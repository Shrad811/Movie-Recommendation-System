"""Poster Service for fetching and caching official TMDB movie posters."""

import json
import os
import urllib.parse
from typing import Dict, Optional
import requests
import streamlit as st

# Path configuration
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTER_CACHE_FILE = os.path.join(PROJECT_ROOT, "poster_cache.json")
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

# In-memory copy of disk cache
_DISK_CACHE: Dict[str, str] = {}


def _load_disk_cache() -> None:
    """Load poster cache from JSON file."""
    global _DISK_CACHE
    if os.path.exists(POSTER_CACHE_FILE):
        try:
            with open(POSTER_CACHE_FILE, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    _DISK_CACHE.clear()
                    _DISK_CACHE.update(loaded)
        except Exception:
            _DISK_CACHE.clear()


def _save_disk_cache() -> None:
    """Save in-memory cache to JSON file."""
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


@st.cache_data(show_spinner=False)
def get_poster_url(movie_id: int, title: str = "") -> str:
    """Fetch official TMDB poster URL with two-layer (Streamlit memory + disk JSON) caching.
    
    Returns:
        High-resolution official poster URL from TMDB if available,
        otherwise returns a dark-themed placeholder image URL.
    """
    key = str(movie_id)

    # 1. Check disk cache first
    if key in _DISK_CACHE and _DISK_CACHE[key]:
        return _DISK_CACHE[key]

    api_key = get_tmdb_api_key()
    if not api_key:
        return get_placeholder_url(title)

    # 2. Query TMDB API
    try:
        endpoint = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
        resp = requests.get(endpoint, timeout=4)
        if resp.status_code == 200:
            data = resp.json()
            poster_path = data.get("poster_path")
            if poster_path:
                poster_url = f"{TMDB_IMAGE_BASE}{poster_path}"
                _DISK_CACHE[key] = poster_url
                _save_disk_cache()
                return poster_url
    except Exception:
        pass

    # 3. Fallback placeholder
    fallback = get_placeholder_url(title)
    return fallback
