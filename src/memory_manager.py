"""Extensible User Memory & Preference System for Movie Recommendation System."""

import csv
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.metadata_parser import extract_actors, extract_genres

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MEMORY_FILE = os.path.join(PROJECT_ROOT, "user_memory.json")
DEFAULT_MOVIES_CSV = os.path.join(PROJECT_ROOT, "data", "movies.csv")

VALID_STATES = {"default", "watchlist", "watched"}
STATE_DISPLAY_MAP = {
    "default": "Default",
    "watchlist": "On Watchlist",
    "watched": "Watched",
}
_EMPTY_DIRECTOR_VALUES = {"unknown", "nan", "n/a", "none"}
_MAX_INTERACTION_HISTORY = 500


def _empty_profile() -> Dict[str, Dict[str, int]]:
    """Return a fresh, empty user taste profile structure."""
    return {
        "favorite_genres": {},
        "favorite_directors": {},
        "favorite_actors": {},
    }


def _empty_memory() -> Dict[str, Any]:
    """Return a fresh, empty persistent memory schema."""
    return {
        "user_profile": _empty_profile(),
        "movie_states": {},
        "interaction_history": [],
    }


def _adjust_affinity_weights(
    bucket: Dict[str, int],
    keys: List[str],
    weight_delta: int,
) -> None:
    """Increment or decrement affinity weights for a set of metadata keys."""
    for key in keys:
        if not key:
            continue
        curr = bucket.get(key, 0)
        new_val = max(0, curr + weight_delta)
        if new_val > 0:
            bucket[key] = new_val
        elif key in bucket:
            del bucket[key]


class MemoryManager:
    """Manages persistent user preferences, 3-state movie tracking, and interaction logs."""

    def __init__(self, memory_file: str = DEFAULT_MEMORY_FILE):
        self.memory_file = memory_file
        self.data: Dict[str, Any] = _empty_memory()
        self.load()

        if (
            os.path.abspath(self.memory_file) == os.path.abspath(DEFAULT_MEMORY_FILE)
            and self.needs_profile_migration()
            and os.path.exists(DEFAULT_MOVIES_CSV)
        ):
            self._auto_migrate_from_csv(DEFAULT_MOVIES_CSV)

    def load(self) -> None:
        """Load persistent user memory from JSON, initializing cleanly if missing or corrupt."""
        if not os.path.exists(self.memory_file):
            self.save()
            return

        if os.path.getsize(self.memory_file) == 0:
            self.save()
            return

        try:
            with open(self.memory_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)

            if not isinstance(loaded, dict):
                self.save()
                return

            profile = loaded.get("user_profile")
            if not isinstance(profile, dict):
                profile = {}

            self.data["user_profile"] = {
                "favorite_genres": profile.get("favorite_genres", {})
                if isinstance(profile.get("favorite_genres"), dict)
                else {},
                "favorite_directors": profile.get("favorite_directors", {})
                if isinstance(profile.get("favorite_directors"), dict)
                else {},
                "favorite_actors": profile.get("favorite_actors", {})
                if isinstance(profile.get("favorite_actors"), dict)
                else {},
            }
            states = loaded.get("movie_states")
            self.data["movie_states"] = states if isinstance(states, dict) else {}
            history = loaded.get("interaction_history")
            self.data["interaction_history"] = history if isinstance(history, list) else []
        except (json.JSONDecodeError, OSError, TypeError) as exc:
            logger.warning("Initializing fresh memory after load error (%s).", exc)
            self.save()

    def save(self) -> None:
        """Atomically persist user memory to disk as UTF-8 JSON."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.memory_file)), exist_ok=True)
            temp_file = f"{self.memory_file}.tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            os.replace(temp_file, self.memory_file)
        except OSError as exc:
            logger.warning("Failed to save user memory to %s: %s", self.memory_file, exc)

    @staticmethod
    def _get_timestamp() -> str:
        """Return current UTC timestamp in ISO-8601 format."""
        return datetime.now(timezone.utc).isoformat()

    def get_status(self, movie_id: Any) -> str:
        """Return the tracking status for a movie (``'default'``, ``'watchlist'``, or ``'watched'``)."""
        entry = self.data["movie_states"].get(str(movie_id))
        if isinstance(entry, dict):
            status = str(entry.get("status", "default")).lower()
            return status if status in VALID_STATES else "default"
        return "default"

    def get_status_display(self, movie_id: Any) -> str:
        """Return human-readable label for a movie's current tracking status."""
        return STATE_DISPLAY_MAP.get(self.get_status(movie_id), "Default")

    def set_status(
        self,
        movie_id: Any,
        title: str,
        status: str,
        movie_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Update a movie's tracking status, adjust taste affinities, and persist.

        Args:
            movie_id: Unique movie identifier.
            title: Movie title for display and interaction logs.
            status: Target status (``'default'``, ``'watchlist'``, or ``'watched'``).
            movie_data: Optional metadata dict (``genres``, ``director``, ``cast``) used
                to update taste profile weights.

        Returns:
            Normalized status string.

        Raises:
            ValueError: If ``status`` is not one of ``VALID_STATES``.
        """
        normalized_status = status.strip().lower()
        if normalized_status not in VALID_STATES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_STATES}")

        key = str(movie_id)
        prev_status = self.get_status(movie_id)

        # Avoid double-counting affinities or redundant disk writes when status is unchanged
        if prev_status == normalized_status:
            return normalized_status

        self.data["movie_states"][key] = {
            "title": title,
            "status": normalized_status,
            "updated_at": self._get_timestamp(),
        }

        if movie_data:
            self._update_affinities(movie_data, normalized_status, prev_status)

        self.log_interaction(
            action="status_change",
            movie_id=movie_id,
            query=title,
            extra={"status": normalized_status, "previous_status": prev_status},
        )

        self.save()
        return normalized_status

    @staticmethod
    def _compute_weight_delta(new_status: str, prev_status: str) -> int:
        """Compute affinity weight change for a status transition."""
        weights = {"default": 0, "watchlist": 1, "watched": 2}
        return weights.get(new_status, 0) - weights.get(prev_status, 0)

    def _update_affinities(
        self,
        movie_data: Dict[str, Any],
        new_status: str,
        prev_status: str,
    ) -> None:
        """Update favorite genres, directors, and actors in user profile."""
        weight_delta = self._compute_weight_delta(new_status, prev_status)
        if weight_delta == 0:
            return

        profile = self.data.setdefault("user_profile", _empty_profile())

        genres_list = extract_genres(str(movie_data.get("genres", "")))
        _adjust_affinity_weights(profile["favorite_genres"], genres_list, weight_delta)

        raw_director = str(movie_data.get("director", "")).strip()
        if raw_director and raw_director.lower() not in _EMPTY_DIRECTOR_VALUES:
            _adjust_affinity_weights(profile["favorite_directors"], [raw_director], weight_delta)

        raw_cast = str(movie_data.get("cast", "")).strip()
        if raw_cast:
            actors = extract_actors(raw_cast, max_actors=3)
            _adjust_affinity_weights(profile["favorite_actors"], actors, weight_delta)

    def log_interaction(
        self,
        action: str,
        movie_id: Optional[Any] = None,
        query: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an event to the capped interaction history log."""
        entry: Dict[str, Any] = {
            "action": action,
            "movie_id": movie_id,
            "query": query,
            "timestamp": self._get_timestamp(),
        }
        if extra:
            entry.update(extra)

        self.data["interaction_history"].append(entry)
        if len(self.data["interaction_history"]) > _MAX_INTERACTION_HISTORY:
            self.data["interaction_history"] = self.data["interaction_history"][-_MAX_INTERACTION_HISTORY:]

    def _get_movies_by_status(self, target_status: str) -> List[Dict[str, Any]]:
        """Return movie state entries matching ``target_status``, newest first."""
        result = [
            {
                "movie_id": movie_id,
                "title": info.get("title", ""),
                "updated_at": info.get("updated_at", ""),
            }
            for movie_id, info in self.data.get("movie_states", {}).items()
            if isinstance(info, dict) and info.get("status") == target_status
        ]
        return sorted(result, key=lambda x: x["updated_at"], reverse=True)

    def get_watchlist(self) -> List[Dict[str, Any]]:
        """Return list of movies currently on the user's Watchlist, newest first."""
        return self._get_movies_by_status("watchlist")

    def get_watched(self) -> List[Dict[str, Any]]:
        """Return list of movies marked as Watched, newest first."""
        return self._get_movies_by_status("watched")

    def get_user_profile(self) -> Dict[str, Any]:
        """Return user taste profile dictionaries."""
        return self.data.get("user_profile", _empty_profile())

    def get_interaction_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return the most recent interaction events, newest first."""
        history = self.data.get("interaction_history", [])
        if limit <= 0:
            return []
        return list(reversed(history[-limit:]))

    def reset_memory(self) -> None:
        """Reset all user profile weights, movie states, and interaction history."""
        self.data = _empty_memory()
        self.save()

    def needs_profile_migration(self) -> bool:
        """Detect whether ``user_profile`` contains fragmented single-word actor/genre tokens."""
        profile = self.get_user_profile()
        fav_actors = profile.get("favorite_actors", {})
        fav_genres = profile.get("favorite_genres", {})

        has_single_word_actor = any(" " not in k.strip() for k in fav_actors.keys() if k.strip())
        has_split_genre = any(g in fav_genres for g in ("Science", "Fiction", "TV", "Movie"))
        return bool(self.data.get("movie_states")) and (has_single_word_actor or has_split_genre)

    def rebuild_profile_from_lookup(self, movie_lookup: Dict[str, Dict[str, Any]]) -> bool:
        """Rebuild taste profile weights cleanly from ``movie_states`` and a metadata lookup map."""
        states = self.data.get("movie_states", {})
        if not states or not movie_lookup:
            return False

        self.data["user_profile"] = _empty_profile()

        for mid_str, info in states.items():
            if not isinstance(info, dict):
                continue
            status = str(info.get("status", "default")).lower()
            if status in ("watched", "watchlist"):
                movie_data = movie_lookup.get(str(mid_str))
                if movie_data:
                    self._update_affinities(movie_data, status, "default")

        self.save()
        return True

    def rebuild_profile_from_df(self, df: Any) -> bool:
        """Rebuild ``user_profile`` from a pandas DataFrame containing ``id, genres, director, cast``."""
        if df is None or getattr(df, "empty", True):
            return False
        lookup: Dict[str, Dict[str, Any]] = {}
        for _, row in df[["id", "genres", "director", "cast"]].iterrows():
            try:
                mid_key = str(int(row["id"]))
            except (TypeError, ValueError):
                continue
            lookup[mid_key] = {
                "genres": str(row.get("genres", "") or ""),
                "director": str(row.get("director", "") or ""),
                "cast": str(row.get("cast", "") or ""),
            }
        return self.rebuild_profile_from_lookup(lookup)

    def _auto_migrate_from_csv(self, csv_path: str) -> None:
        """Lightweight startup migration from ``movies.csv`` when fragmented profile entries exist."""
        try:
            target_ids = {
                str(mid)
                for mid, info in self.data.get("movie_states", {}).items()
                if isinstance(info, dict) and info.get("status") in ("watched", "watchlist")
            }
            if not target_ids:
                return
            lookup: Dict[str, Dict[str, Any]] = {}
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rid = str(row.get("id", "")).strip()
                    if rid in target_ids:
                        lookup[rid] = {
                            "genres": row.get("genres", ""),
                            "director": row.get("director", ""),
                            "cast": row.get("cast", ""),
                        }
                        if len(lookup) == len(target_ids):
                            break
            if lookup:
                self.rebuild_profile_from_lookup(lookup)
        except Exception as exc:
            logger.debug("Auto-migration skipped: %s", exc)
