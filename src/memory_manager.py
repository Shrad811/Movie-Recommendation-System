"""Extensible User Memory & Preference System for Movie Recommendation System."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from src.metadata_parser import extract_actors, extract_genres

DEFAULT_MEMORY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_memory.json"
)
DEFAULT_MOVIES_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "movies.csv"
)

VALID_STATES = {"default", "watchlist", "watched"}
STATE_DISPLAY_MAP = {
    "default": "Default",
    "watchlist": "On Watchlist",
    "watched": "Watched",
}


class MemoryManager:
    """Manages persistent user preferences, movie states, and interaction history."""

    def __init__(self, memory_file: str = DEFAULT_MEMORY_FILE):
        self.memory_file = memory_file
        self.data: Dict[str, Any] = {
            "user_profile": {
                "favorite_genres": {},
                "favorite_directors": {},
                "favorite_actors": {},
            },
            "movie_states": {},
            "interaction_history": [],
        }
        self.load()
        if (
            os.path.abspath(self.memory_file) == os.path.abspath(DEFAULT_MEMORY_FILE)
            and self.needs_profile_migration()
            and os.path.exists(DEFAULT_MOVIES_CSV)
        ):
            self._auto_migrate_from_csv(DEFAULT_MOVIES_CSV)

    def load(self) -> None:
        """Load persistent user memory from JSON file if exists."""
        if os.path.exists(self.memory_file):
            if os.path.getsize(self.memory_file) == 0:
                self.save()
                return
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    if isinstance(loaded, dict):
                        profile = loaded.get("user_profile")
                        if not isinstance(profile, dict):
                            profile = {}
                        self.data["user_profile"] = {
                            "favorite_genres": profile.get("favorite_genres", {}) if isinstance(profile.get("favorite_genres"), dict) else {},
                            "favorite_directors": profile.get("favorite_directors", {}) if isinstance(profile.get("favorite_directors"), dict) else {},
                            "favorite_actors": profile.get("favorite_actors", {}) if isinstance(profile.get("favorite_actors"), dict) else {},
                        }
                        states = loaded.get("movie_states")
                        self.data["movie_states"] = states if isinstance(states, dict) else {}
                        history = loaded.get("interaction_history")
                        self.data["interaction_history"] = history if isinstance(history, list) else []
                    else:
                        self.save()
            except (json.JSONDecodeError, OSError, TypeError) as e:
                print(f"Notice: Initializing fresh memory ({e}).")
                self.save()
        else:
            self.save()

    def save(self) -> None:
        """Save persistent user memory to JSON file."""
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.memory_file)), exist_ok=True)
            temp_file = self.memory_file + ".tmp"
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
            os.replace(temp_file, self.memory_file)
        except OSError as e:
            print(f"Warning: Failed to save user memory to {self.memory_file}: {e}")

    def _get_timestamp(self) -> str:
        """Return ISO-8601 UTC timestamp."""
        return datetime.now(timezone.utc).isoformat()

    def get_status(self, movie_id: Any) -> str:
        """Get the current state of a movie. Defaults to 'default'."""
        key = str(movie_id)
        entry = self.data["movie_states"].get(key)
        if entry and isinstance(entry, dict):
            status = entry.get("status", "default").lower()
            return status if status in VALID_STATES else "default"
        return "default"

    def get_status_display(self, movie_id: Any) -> str:
        """Get formatted display label for movie state."""
        return STATE_DISPLAY_MAP.get(self.get_status(movie_id), "Default")

    def set_status(
        self,
        movie_id: Any,
        title: str,
        status: str,
        movie_data: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Set or toggle the state of a movie (default, watchlist, watched)."""
        normalized_status = status.strip().lower()
        if normalized_status not in VALID_STATES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {VALID_STATES}")

        key = str(movie_id)
        prev_status = self.get_status(movie_id)

        # Avoid double-counting affinities or redundant writes if status is unchanged
        if prev_status == normalized_status:
            return normalized_status

        self.data["movie_states"][key] = {
            "title": title,
            "status": normalized_status,
            "updated_at": self._get_timestamp(),
        }

        # Update user profile affinities when marked as watched or watchlist
        if movie_data:
            self._update_affinities(movie_data, normalized_status, prev_status)

        # Log to interaction history
        self.log_interaction(
            action="status_change",
            movie_id=movie_id,
            query=title,
            extra={"status": normalized_status, "previous_status": prev_status},
        )

        self.save()
        return normalized_status

    def _update_affinities(
        self,
        movie_data: Dict[str, Any],
        new_status: str,
        prev_status: str,
    ) -> None:
        """Update favorite genres, directors, and actors in user profile."""
        weight_delta = 0
        if new_status == "watched":
            weight_delta = 2 if prev_status != "watched" else 0
        elif new_status == "watchlist":
            weight_delta = 1 if prev_status == "default" else (-1 if prev_status == "watched" else 0)
        elif new_status == "default":
            weight_delta = -2 if prev_status == "watched" else (-1 if prev_status == "watchlist" else 0)

        if weight_delta == 0:
            return

        profile = self.data.setdefault("user_profile", {
            "favorite_genres": {},
            "favorite_directors": {},
            "favorite_actors": {},
        })

        # Update Genres
        raw_genres = str(movie_data.get("genres", ""))
        genres_list = extract_genres(raw_genres)
        for genre in genres_list:
            curr = profile["favorite_genres"].get(genre, 0)
            new_val = max(0, curr + weight_delta)
            if new_val > 0:
                profile["favorite_genres"][genre] = new_val
            elif genre in profile["favorite_genres"]:
                del profile["favorite_genres"][genre]

        # Update Director
        raw_director = str(movie_data.get("director", "")).strip()
        if raw_director and raw_director.lower() not in {"unknown", "nan", "n/a"}:
            curr = profile["favorite_directors"].get(raw_director, 0)
            new_val = max(0, curr + weight_delta)
            if new_val > 0:
                profile["favorite_directors"][raw_director] = new_val
            elif raw_director in profile["favorite_directors"]:
                del profile["favorite_directors"][raw_director]

        # Update Actors (top 3 full names)
        raw_cast = str(movie_data.get("cast", "")).strip()
        if raw_cast:
            actors = extract_actors(raw_cast, max_actors=3)
            for actor in actors:
                curr = profile["favorite_actors"].get(actor, 0)
                new_val = max(0, curr + weight_delta)
                if new_val > 0:
                    profile["favorite_actors"][actor] = new_val
                elif actor in profile["favorite_actors"]:
                    del profile["favorite_actors"][actor]

    def log_interaction(
        self,
        action: str,
        movie_id: Optional[Any] = None,
        query: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append an event to the interaction history."""
        entry: Dict[str, Any] = {
            "action": action,
            "movie_id": movie_id,
            "query": query,
            "timestamp": self._get_timestamp(),
        }
        if extra:
            entry.update(extra)

        self.data["interaction_history"].append(entry)
        # Cap interaction history to latest 500 events to prevent unbounded growth
        if len(self.data["interaction_history"]) > 500:
            self.data["interaction_history"] = self.data["interaction_history"][-500:]

    def get_watchlist(self) -> List[Dict[str, Any]]:
        """Return list of movies currently on the user's Watchlist."""
        result = []
        for movie_id, info in self.data.get("movie_states", {}).items():
            if info.get("status") == "watchlist":
                result.append({
                    "movie_id": movie_id,
                    "title": info.get("title", ""),
                    "updated_at": info.get("updated_at", ""),
                })
        return sorted(result, key=lambda x: x["updated_at"], reverse=True)

    def get_watched(self) -> List[Dict[str, Any]]:
        """Return list of movies marked as Watched."""
        result = []
        for movie_id, info in self.data.get("movie_states", {}).items():
            if info.get("status") == "watched":
                result.append({
                    "movie_id": movie_id,
                    "title": info.get("title", ""),
                    "updated_at": info.get("updated_at", ""),
                })
        return sorted(result, key=lambda x: x["updated_at"], reverse=True)

    def get_user_profile(self) -> Dict[str, Any]:
        """Return user taste profile."""
        return self.data.get("user_profile", {
            "favorite_genres": {},
            "favorite_directors": {},
            "favorite_actors": {},
        })

    def reset_memory(self) -> None:
        """Reset all user profile weights, movie states, and interaction history."""
        self.data = {
            "user_profile": {
                "favorite_genres": {},
                "favorite_directors": {},
                "favorite_actors": {},
            },
            "movie_states": {},
            "interaction_history": [],
        }
        self.save()

    def needs_profile_migration(self) -> bool:
        """Detect if user_profile contains fragmented single-word actor/genre tokens."""
        profile = self.get_user_profile()
        fav_actors = profile.get("favorite_actors", {})
        fav_genres = profile.get("favorite_genres", {})

        has_single_word_actor = any(" " not in k.strip() for k in fav_actors.keys() if k.strip())
        has_split_genre = any(g in fav_genres for g in ("Science", "Fiction", "TV", "Movie"))
        return bool(self.data.get("movie_states")) and (has_single_word_actor or has_split_genre)

    def rebuild_profile_from_lookup(self, movie_lookup: Dict[str, Dict[str, Any]]) -> bool:
        """Rebuild favorite_genres, favorite_directors, and favorite_actors cleanly from movie_states."""
        states = self.data.get("movie_states", {})
        if not states or not movie_lookup:
            return False

        self.data["user_profile"] = {
            "favorite_genres": {},
            "favorite_directors": {},
            "favorite_actors": {},
        }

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
        """Rebuild user_profile from a pandas DataFrame containing id, genres, director, cast."""
        if df is None or getattr(df, "empty", True):
            return False
        lookup: Dict[str, Dict[str, Any]] = {}
        for _, row in df[["id", "genres", "director", "cast"]].iterrows():
            lookup[str(int(row["id"]))] = {
                "genres": str(row.get("genres", "") or ""),
                "director": str(row.get("director", "") or ""),
                "cast": str(row.get("cast", "") or ""),
            }
        return self.rebuild_profile_from_lookup(lookup)

    def _auto_migrate_from_csv(self, csv_path: str) -> None:
        """Lightweight startup migration from movies.csv when fragmented profile entries exist."""
        try:
            import csv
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
        except Exception:
            pass
