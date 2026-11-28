"""TMDB API Client with high-res poster fetching and fallback poster cards."""

import os
import urllib.parse
from typing import Optional

# Optional TMDB API key from environment
TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"


def get_movie_poster_url(movie_id: int, title: str, release_year: str = "") -> str:
    """Retrieve official poster URL if TMDB_API_KEY is available, or return a sleek styled placeholder."""
    if TMDB_API_KEY:
        try:
            import requests
            url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}"
            resp = requests.get(url, timeout=3)
            if resp.status_code == 200:
                data = resp.json()
                poster_path = data.get("poster_path")
                if poster_path:
                    return f"{TMDB_IMAGE_BASE}{poster_path}"
        except Exception:
            pass

    # High quality fallback placeholder image with movie title & year encoded
    encoded_text = urllib.parse.quote(f"{title} ({release_year})" if release_year else title)
    return f"https://placehold.co/400x600/1e293b/f8fafc?text={encoded_text}"
