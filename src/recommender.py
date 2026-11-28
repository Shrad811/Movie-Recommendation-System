"""Movie Recommender Engine preserving notebook logic with IMDb weighted ranking & caching."""

import difflib
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import load_movies_data
from src.metadata_parser import extract_actors, extract_genres

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
SIMILARITY_CACHE_FILE = os.path.join(DEFAULT_CACHE_DIR, "similarity_matrix.npz")


class MovieRecommender:
    """Content-based Movie Recommendation Engine.

    Preserves the NLP content-based filtering pipeline:
    - Combined TF-IDF representation over genres, keywords, tagline, cast, and director
    - On-demand sparse cosine similarity for low memory footprint
    - High-recall exact/prefix/substring search with ``difflib`` fuzzy fallback
    - IMDb Weighted Rating formula for Top-Rated discovery
    - Personalized home feed blending similarity, taste profile affinity, and ratings
    """

    def __init__(self, csv_path: Optional[str] = None, use_cache: bool = True):
        self.csv_path = csv_path
        self.use_cache = use_cache
        self.df: pd.DataFrame = pd.DataFrame()
        self.movie_name_list: List[str] = []
        self.tfidf_matrix: Optional[sp.csr_matrix] = None
        self._top_rated_cache: Optional[pd.DataFrame] = None
        self._title_to_indices: Dict[str, List[int]] = {}

        self._initialize()

    def _initialize(self) -> None:
        """Load dataset and load or build the sparse TF-IDF feature matrix."""
        self.df = load_movies_data(self.csv_path) if self.csv_path else load_movies_data()
        self.movie_name_list = self.df["title"].astype(str).tolist()

        self._title_to_indices = {}
        for idx, title in enumerate(self.movie_name_list):
            self._title_to_indices.setdefault(title, []).append(idx)

        csv_file = self.csv_path or os.path.join(DEFAULT_CACHE_DIR, "movies.csv")
        csv_mtime = os.path.getmtime(csv_file) if os.path.exists(csv_file) else 0.0
        cache_mtime = os.path.getmtime(SIMILARITY_CACHE_FILE) if os.path.exists(SIMILARITY_CACHE_FILE) else 0.0

        if self.use_cache and os.path.exists(SIMILARITY_CACHE_FILE) and cache_mtime >= csv_mtime:
            try:
                loaded_mat = sp.load_npz(SIMILARITY_CACHE_FILE)
                if loaded_mat.shape[0] == len(self.df):
                    self.tfidf_matrix = loaded_mat
                    return
            except Exception as exc:
                logger.debug("Rebuilding TF-IDF cache after load error: %s", exc)

        combined_features = (
            self.df["genres"]
            + " "
            + self.df["keywords"]
            + " "
            + self.df["tagline"]
            + " "
            + self.df["cast"]
            + " "
            + self.df["director"]
        )

        vectorizer = TfidfVectorizer()
        self.tfidf_matrix = vectorizer.fit_transform(combined_features)

        if self.use_cache:
            try:
                cache_dir = os.path.dirname(os.path.abspath(SIMILARITY_CACHE_FILE))
                os.makedirs(cache_dir, exist_ok=True)
                sp.save_npz(SIMILARITY_CACHE_FILE, self.tfidf_matrix)
            except Exception as exc:
                logger.warning("Failed to cache TF-IDF matrix: %s", exc)

    # ==========================================
    # 1. Home Page / Top-Rated Discovery
    # ==========================================
    def get_top_rated_movies(self, top_n: int = 15, percentile: float = 0.80) -> List[Dict[str, Any]]:
        """Curate top-rated movies using IMDb's weighted rating formula.

        Formula:
            ``W = (v / (v + m)) * R + (m / (v + m)) * C``
        where ``v`` is ``vote_count``, ``m`` is the ``percentile`` quantile of
        ``vote_count``, ``R`` is ``vote_average``, and ``C`` is the catalog mean rating.
        """
        if self._top_rated_cache is not None and len(self._top_rated_cache) >= top_n:
            sub = self._top_rated_cache.head(top_n)
            return [self._row_to_dict(row) for _, row in sub.iterrows()]

        if self.df.empty:
            return []

        votes = self.df["vote_count"].to_numpy(dtype=float)
        ratings = self.df["vote_average"].to_numpy(dtype=float)
        mean_rating = float(ratings.mean())
        min_votes = float(self.df["vote_count"].quantile(percentile))

        qualified = self.df[self.df["vote_count"] >= min_votes].copy()
        if qualified.empty:
            return []

        q_votes = qualified["vote_count"].to_numpy(dtype=float)
        q_ratings = qualified["vote_average"].to_numpy(dtype=float)
        denom = q_votes + min_votes
        qualified["weighted_score"] = np.where(
            denom > 0,
            (q_votes / denom) * q_ratings + (min_votes / denom) * mean_rating,
            mean_rating,
        )
        qualified = qualified.sort_values(by="weighted_score", ascending=False)
        self._top_rated_cache = qualified

        sub = qualified.head(top_n)
        return [self._row_to_dict(row) for _, row in sub.iterrows()]

    def get_all_genres(self) -> List[str]:
        """Return sorted list of unique genres available across the catalog."""
        genres_set = set()
        for raw in self.df["genres"]:
            genres_set.update(extract_genres(str(raw)))
        return sorted(genres_set)

    # ==========================================
    # 2. Search & Fuzzy Matching
    # ==========================================
    def _sort_indices_by_popularity(self, indices: List[int]) -> List[int]:
        """Sort DataFrame row indices descending by ``vote_count`` and ``popularity``."""
        if not indices:
            return []
        sub = self.df.iloc[indices]
        sorted_sub = sub.sort_values(by=["vote_count", "popularity"], ascending=[False, False])
        return list(sorted_sub.index)

    def search_movies(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Search movies returning up to ``limit`` ranked matches.

        Ranking tiers:
        1. Exact case-insensitive title matches
        2. Prefix title matches
        3. Substring title matches
        4. ``difflib.get_close_matches`` fuzzy fallback (cutoff=0.5)
        """
        clean_query = query.strip()
        if not clean_query or limit <= 0:
            return []

        lower_query = clean_query.lower()
        exact_indices: List[int] = []
        prefix_indices: List[int] = []
        substring_indices: List[int] = []

        for idx, title in enumerate(self.movie_name_list):
            title_lower = title.lower()
            if title_lower == lower_query:
                exact_indices.append(idx)
            elif title_lower.startswith(lower_query):
                prefix_indices.append(idx)
            elif lower_query in title_lower:
                substring_indices.append(idx)

        ordered_indices: List[int] = []
        seen_indices = set()

        for bucket in (exact_indices, prefix_indices, substring_indices):
            for idx in self._sort_indices_by_popularity(bucket):
                if idx not in seen_indices:
                    seen_indices.add(idx)
                    ordered_indices.append(idx)

        if len(ordered_indices) < limit:
            remaining_slots = limit - len(ordered_indices)
            fuzzy_titles = difflib.get_close_matches(
                clean_query, self.movie_name_list, n=remaining_slots * 2, cutoff=0.5
            )
            fuzzy_indices: List[int] = []
            for ft in fuzzy_titles:
                for f_idx in self._title_to_indices.get(ft, []):
                    if f_idx not in seen_indices:
                        fuzzy_indices.append(f_idx)

            for idx in self._sort_indices_by_popularity(fuzzy_indices):
                if idx not in seen_indices:
                    seen_indices.add(idx)
                    ordered_indices.append(idx)
                if len(ordered_indices) >= limit:
                    break

        return [self._row_to_dict(self.df.loc[idx]) for idx in ordered_indices[:limit]]

    def find_close_matches(self, query: str, n: int = 5, cutoff: float = 0.6) -> List[str]:
        """Find close matching movie titles using exact check followed by ``difflib``."""
        clean_query = query.strip()
        if not clean_query:
            return []

        lower_query = clean_query.lower()
        exact_matches = [t for t in self.movie_name_list if t.lower() == lower_query]
        if exact_matches:
            return exact_matches

        return difflib.get_close_matches(clean_query, self.movie_name_list, n=n, cutoff=cutoff)

    def get_movie_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Look up movie details by exact title."""
        indices = self._title_to_indices.get(title)
        if indices:
            return self._row_to_dict(self.df.iloc[indices[0]])
        return None

    def get_movie_by_id(self, movie_id: Any) -> Optional[Dict[str, Any]]:
        """Look up movie details by TMDB ID or positional fallback index."""
        try:
            int_id = int(movie_id)
            match_id = self.df[self.df["id"] == int_id]
            if not match_id.empty:
                return self._row_to_dict(match_id.iloc[0])
        except (ValueError, TypeError):
            pass

        str_id = str(movie_id)
        match_str = self.df[self.df["id"].astype(str) == str_id]
        if not match_str.empty:
            return self._row_to_dict(match_str.iloc[0])

        try:
            int_idx = int(movie_id)
            if 0 <= int_idx < len(self.df):
                return self._row_to_dict(self.df.iloc[int_idx])
        except (ValueError, TypeError):
            pass

        return None

    # ==========================================
    # 3. Content-Based & Personalized Recommendations
    # ==========================================
    def _compute_profile_scores(self, profile: Dict[str, Any], excluded_indices: set) -> np.ndarray:
        """Compute normalized per-movie taste affinity scores from user profile weights."""
        num_movies = len(self.df)
        profile_scores = np.zeros(num_movies, dtype=float)
        fav_genres = profile.get("favorite_genres", {})
        fav_directors = profile.get("favorite_directors", {})
        fav_actors = profile.get("favorite_actors", {})

        if not (fav_genres or fav_directors or fav_actors):
            return profile_scores

        genres_col = self.df["genres"].tolist()
        directors_col = self.df["director"].tolist()
        cast_col = self.df["cast"].tolist()

        for i in range(num_movies):
            if i in excluded_indices:
                continue
            score = 0.0
            if fav_genres:
                score += sum(fav_genres.get(g, 0) for g in extract_genres(str(genres_col[i])))
            if fav_directors:
                d_str = str(directors_col[i]).strip()
                if d_str:
                    score += fav_directors.get(d_str, 0) * 2.0
            if fav_actors:
                c_str = str(cast_col[i]).strip()
                if c_str:
                    score += sum(fav_actors.get(a, 0) for a in extract_actors(c_str, max_actors=3)) * 1.5
            profile_scores[i] = score

        max_profile = profile_scores.max()
        if max_profile > 0:
            profile_scores /= max_profile

        return profile_scores

    def get_personalized_home_recommendations(
        self,
        memory_manager: Any,
        top_n: int = 15,
    ) -> List[Dict[str, Any]]:
        """Compute personalized recommendations from Watched & Watchlist history.

        Score formula:
            ``0.75 * weighted_sim + 0.15 * norm_profile_affinity + 0.10 * norm_rating``
        """
        watched_items = memory_manager.get_watched()
        watchlist_items = memory_manager.get_watchlist()

        if not watched_items and not watchlist_items:
            return []

        seeds: List[Dict[str, Any]] = []
        excluded_indices: set = set()

        for item in watched_items:
            movie = self.get_movie_by_id(item["movie_id"])
            if movie:
                idx = movie["index"]
                seeds.append({
                    "index": idx,
                    "id": movie["id"],
                    "title": movie["title"],
                    "weight": 1.0,
                    "source": "watched",
                })
                excluded_indices.add(idx)

        for item in watchlist_items:
            movie = self.get_movie_by_id(item["movie_id"])
            if movie:
                idx = movie["index"]
                if idx not in excluded_indices:
                    seeds.append({
                        "index": idx,
                        "id": movie["id"],
                        "title": movie["title"],
                        "weight": 0.6,
                        "source": "watchlist",
                    })
                    excluded_indices.add(idx)

        if not seeds or self.tfidf_matrix is None:
            return []

        total_seed_weight = sum(s["weight"] for s in seeds)
        seed_indices = [s["index"] for s in seeds]
        seed_sim_matrix = cosine_similarity(self.tfidf_matrix[seed_indices], self.tfidf_matrix)
        weights = np.array([s["weight"] for s in seeds], dtype=float)
        weighted_sim = (weights @ seed_sim_matrix) / total_seed_weight

        profile_scores = self._compute_profile_scores(memory_manager.get_user_profile(), excluded_indices)
        norm_ratings = self.df["vote_average"].to_numpy(dtype=float) / 10.0

        final_scores = (
            0.75 * weighted_sim
            + 0.15 * profile_scores
            + 0.10 * norm_ratings
        )

        for idx in excluded_indices:
            final_scores[idx] = -1.0

        sorted_indices = np.argsort(final_scores)[::-1]
        recommendations: List[Dict[str, Any]] = []

        for idx in sorted_indices:
            if final_scores[idx] <= 0:
                break
            if idx in excluded_indices:
                continue

            sim_col = seed_sim_matrix[:, idx]
            best_seed_pos = int(np.argmax(sim_col))
            best_seed = seeds[best_seed_pos] if sim_col[best_seed_pos] > -1.0 else None

            if best_seed:
                if best_seed["source"] == "watched":
                    reason = f"Because you watched {best_seed['title']}"
                else:
                    reason = f"Similar to {best_seed['title']} on your Watchlist"
                attributed_movie = best_seed["title"]
            else:
                reason = "Based on your taste profile"
                attributed_movie = ""

            rec_dict = self._row_to_dict(self.df.iloc[idx])
            rec_dict["personalized_score"] = round(float(final_scores[idx]), 4)
            rec_dict["match_percent"] = round(float(weighted_sim[idx]) * 100, 1)
            rec_dict["reason"] = reason
            rec_dict["attributed_movie"] = attributed_movie

            recommendations.append(rec_dict)
            if len(recommendations) >= top_n:
                break

        return recommendations

    def get_recommendations(
        self,
        movie_title_or_id: Any,
        top_n: int = 10,
        include_self: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Generate top-N content-based recommendations for a given movie title or ID."""
        target_row = None
        target_index = None

        if isinstance(movie_title_or_id, str):
            exact_indices = self._title_to_indices.get(movie_title_or_id)
            if exact_indices:
                target_index = exact_indices[0]
                target_row = self.df.iloc[target_index]
            else:
                close = self.find_close_matches(movie_title_or_id, n=1)
                if close:
                    close_indices = self._title_to_indices.get(close[0])
                    if close_indices:
                        target_index = close_indices[0]
                        target_row = self.df.iloc[target_index]

        if target_row is None:
            target = self.get_movie_by_id(movie_title_or_id)
            if target:
                target_index = target["index"]
                target_row = self.df.iloc[target_index]

        if target_row is None or target_index is None or self.tfidf_matrix is None:
            return None, []

        sim_scores = cosine_similarity(self.tfidf_matrix[target_index], self.tfidf_matrix).flatten()
        sorted_indices = np.argsort(sim_scores)[::-1]

        recommendations: List[Dict[str, Any]] = []
        for idx in sorted_indices:
            idx_int = int(idx)
            if not include_self and idx_int == target_index:
                continue
            score = float(sim_scores[idx_int])
            rec_dict = self._row_to_dict(self.df.iloc[idx_int])
            rec_dict["similarity_score"] = round(score, 4)
            rec_dict["match_percent"] = round(score * 100, 1)
            recommendations.append(rec_dict)
            if len(recommendations) >= top_n:
                break

        return self._row_to_dict(target_row), recommendations

    # ==========================================
    # Helper Serialization
    # ==========================================
    def _row_to_dict(self, row: pd.Series) -> Dict[str, Any]:
        """Serialize a DataFrame row into a type-safe dictionary for UI and CLI consumption."""
        raw_date = row.get("release_date", "")
        rel_date = "" if pd.isna(raw_date) else str(raw_date).strip()
        year_match = re.search(r"(\d{4})", rel_date)
        release_year = year_match.group(1) if year_match else "N/A"

        raw_overview = row.get("overview", "")
        overview_text = "" if pd.isna(raw_overview) else str(raw_overview).strip()
        if not overview_text or overview_text.lower() == "nan":
            overview_text = "No overview available."
        overview_snippet = (overview_text[:160] + "...") if len(overview_text) > 160 else overview_text

        raw_tagline = row.get("tagline", "")
        tagline_text = "" if pd.isna(raw_tagline) else str(raw_tagline).strip()
        if tagline_text.lower() == "nan":
            tagline_text = ""

        raw_runtime = row.get("runtime", 0.0)
        try:
            runtime_val = float(raw_runtime) if pd.notnull(raw_runtime) else 0.0
            if runtime_val < 0 or np.isnan(runtime_val):
                runtime_val = 0.0
        except (TypeError, ValueError):
            runtime_val = 0.0

        return {
            "id": int(row.get("id", row.get("index", 0))),
            "index": int(row.get("index", 0)),
            "title": str(row.get("title", "Untitled") or "Untitled"),
            "genres": str(row.get("genres", "") or "").strip(),
            "director": str(row.get("director", "") or "").strip() or "Unknown",
            "cast": str(row.get("cast", "") or "").strip() or "N/A",
            "overview": overview_text,
            "overview_snippet": overview_snippet,
            "tagline": tagline_text,
            "runtime": runtime_val,
            "runtime_display": f"{int(runtime_val)} min" if runtime_val > 0 else "Runtime N/A",
            "vote_average": round(float(row.get("vote_average", 0.0) or 0.0), 1),
            "vote_count": int(row.get("vote_count", 0)),
            "release_date": rel_date,
            "release_year": release_year,
            "weighted_score": round(float(row.get("weighted_score", 0.0)), 2) if "weighted_score" in row else None,
        }
