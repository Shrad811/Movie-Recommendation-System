"""Extensible User Memory & Preference System for Movie Recommendation System."""

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DEFAULT_MEMORY_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "user_memory.json"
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
        genres_list = [g.strip() for g in raw_genres.split() if g.strip()]
        for genre in genres_list:
            curr = profile["favorite_genres"].get(genre, 0)
            new_val = max(0, curr + weight_delta)
            if new_val > 0:
                profile["favorite_genres"][genre] = new_val
            elif genre in profile["favorite_genres"]:
                del profile["favorite_genres"][genre]

        # Update Director
        raw_director = str(movie_data.get("director", "")).strip()
        if raw_director:
            curr = profile["favorite_directors"].get(raw_director, 0)
            new_val = max(0, curr + weight_delta)
            if new_val > 0:
                profile["favorite_directors"][raw_director] = new_val
            elif raw_director in profile["favorite_directors"]:
                del profile["favorite_directors"][raw_director]

        # Update Actors (top 3)
        raw_cast = str(movie_data.get("cast", "")).strip()
        if raw_cast:
            actors = [a.strip() for a in raw_cast.split() if len(a.strip()) > 2][:3]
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
