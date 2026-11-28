"""Movie Recommender Engine preserving notebook logic with IMDb weighted ranking & caching."""

import os
import difflib
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data_loader import SELECTED_FEATURES, load_movies_data

DEFAULT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
)
SIMILARITY_CACHE_FILE = os.path.join(DEFAULT_CACHE_DIR, "similarity_matrix.npz")


class MovieRecommender:
    """Core Movie Recommendation Engine.
    
    Preserves exact NLP content-based filtering from the prototype notebook:
    - Features: genres, keywords, tagline, cast, director
    - TfidfVectorizer + cosine_similarity
    - difflib.get_close_matches for title lookup
    - Caching for instant startup
    - IMDb Weighted Rating formula for Home Page discovery
    """

    def __init__(self, csv_path: Optional[str] = None, use_cache: bool = True):
        self.csv_path = csv_path
        self.use_cache = use_cache
        self.df: pd.DataFrame = pd.DataFrame()
        self.movie_name_list: List[str] = []
        self.similarity: Optional[np.ndarray] = None
        self._top_rated_cache: Optional[pd.DataFrame] = None

        self._initialize()

    def _initialize(self) -> None:
        """Load dataset, build or load similarity matrix."""
        # 1. Load data
        if self.csv_path:
            self.df = load_movies_data(self.csv_path)
        else:
            self.df = load_movies_data()

        self.movie_name_list = self.df["title"].astype(str).tolist()

        # 2. Check cached similarity matrix
        csv_file = self.csv_path or os.path.join(DEFAULT_CACHE_DIR, "movies.csv")
        csv_mtime = os.path.getmtime(csv_file) if os.path.exists(csv_file) else 0
        cache_mtime = os.path.getmtime(SIMILARITY_CACHE_FILE) if os.path.exists(SIMILARITY_CACHE_FILE) else 0

        # Invalidate cache if csv modification time is newer than cache or file is missing
        if self.use_cache and os.path.exists(SIMILARITY_CACHE_FILE) and cache_mtime >= csv_mtime:
            try:
                data = np.load(SIMILARITY_CACHE_FILE)
                if "similarity" in data and data["similarity"].shape == (len(self.df), len(self.df)):
                    self.similarity = data["similarity"]
                    return
            except Exception as e:
                print(f"Notice: Cache invalid ({e}). Recomputing similarity matrix...")

        # 3. Compute TF-IDF and Cosine Similarity (Notebook cells 9 - 17)
        combined_features = (
            self.df["genres"] + " " +
            self.df["keywords"] + " " +
            self.df["tagline"] + " " +
            self.df["cast"] + " " +
            self.df["director"]
        )

        vectorizer = TfidfVectorizer()
        feature_vectors = vectorizer.fit_transform(combined_features)
        self.similarity = cosine_similarity(feature_vectors)

        # 4. Save to cache
        if self.use_cache:
            try:
                os.makedirs(DEFAULT_CACHE_DIR, exist_ok=True)
                np.savez_compressed(SIMILARITY_CACHE_FILE, similarity=self.similarity)
            except Exception as e:
                print(f"Warning: Failed to cache similarity matrix: {e}")

    # ==========================================
    # 1. Home Page / Top-Rated Discovery
    # ==========================================
    def get_top_rated_movies(self, top_n: int = 15, percentile: float = 0.80) -> List[Dict[str, Any]]:
        """Calculate IMDb's weighted rating formula to curate the Home Page discovery list.
        
        Formula:
            W = (v / (v + m)) * R + (m / (v + m)) * C
        Where:
            v = number of votes for the movie (vote_count)
            m = minimum votes required to be listed (percentile quantile of vote_count, default 80th)
            R = average rating of the movie (vote_average)
            C = mean vote across all movies
        """
        if self._top_rated_cache is not None and len(self._top_rated_cache) >= top_n:
            sub = self._top_rated_cache.head(top_n)
            return [self._row_to_dict(row) for _, row in sub.iterrows()]

        # Ensure valid vote columns
        v = self.df["vote_count"]
        R = self.df["vote_average"]
        C = R.mean()
        m = v.quantile(percentile)

        # Filter movies that have at least m votes
        qualified = self.df[self.df["vote_count"] >= m].copy()

        # Compute weighted rating
        def weighted_rating(row):
            count = row["vote_count"]
            avg = row["vote_average"]
            return (count / (count + m) * avg) + (m / (count + m) * C)

        qualified["weighted_score"] = qualified.apply(weighted_rating, axis=1)
        qualified = qualified.sort_values(by="weighted_score", ascending=False)
        self._top_rated_cache = qualified

        sub = qualified.head(top_n)
        return [self._row_to_dict(row) for _, row in sub.iterrows()]

    # ==========================================
    # 2. Search & Fuzzy Matching
    # ==========================================
    def search_movies(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        """Search movies returning a ranked list of up to `limit` matches.
        
        Strategy:
        1. Exact and Substring Case-Insensitive Matches:
           - Exact title match (highest priority)
           - Title starts with query (prefix matches)
           - Title contains query anywhere (substring matches)
           - Matches are sorted by popularity / vote_count descending.
        2. Fuzzy Matches:
           - Supplement remaining slots up to limit using difflib.get_close_matches (cutoff=0.5)
           - Deduplicate so already matched movies are not repeated.
        """
        clean_query = query.strip()
        if not clean_query:
            return []

        lower_query = clean_query.lower()
        exact_indices: List[int] = []
        prefix_indices: List[int] = []
        substring_indices: List[int] = []
        seen_indices = set()

        for idx, title in enumerate(self.movie_name_list):
            title_lower = title.lower()
            if title_lower == lower_query:
                exact_indices.append(idx)
            elif title_lower.startswith(lower_query):
                prefix_indices.append(idx)
            elif lower_query in title_lower:
                substring_indices.append(idx)

        # Helper to sort a list of indices by vote_count & popularity descending
        def sort_indices(indices: List[int]) -> List[int]:
            if not indices:
                return []
            sub = self.df.iloc[indices]
            sorted_sub = sub.sort_values(by=["vote_count", "popularity"], ascending=[False, False])
            return list(sorted_sub.index)

        ordered_indices: List[int] = []

        for idx in sort_indices(exact_indices):
            if idx not in seen_indices:
                seen_indices.add(idx)
                ordered_indices.append(idx)

        for idx in sort_indices(prefix_indices):
            if idx not in seen_indices:
                seen_indices.add(idx)
                ordered_indices.append(idx)

        for idx in sort_indices(substring_indices):
            if idx not in seen_indices:
                seen_indices.add(idx)
                ordered_indices.append(idx)

        # 2. Fuzzy matches if remaining slots available
        if len(ordered_indices) < limit:
            remaining_slots = limit - len(ordered_indices)
            fuzzy_titles = difflib.get_close_matches(
                clean_query, self.movie_name_list, n=remaining_slots * 2, cutoff=0.5
            )
            fuzzy_indices = []
            for ft in fuzzy_titles:
                matches = self.df[self.df["title"] == ft]
                if not matches.empty:
                    f_idx = matches.index[0]
                    if f_idx not in seen_indices:
                        fuzzy_indices.append(f_idx)

            for idx in sort_indices(fuzzy_indices):
                if idx not in seen_indices:
                    seen_indices.add(idx)
                    ordered_indices.append(idx)
                if len(ordered_indices) >= limit:
                    break

        final_indices = ordered_indices[:limit]
        return [self._row_to_dict(self.df.loc[idx]) for idx in final_indices]

    def find_close_matches(self, query: str, n: int = 5, cutoff: float = 0.6) -> List[str]:
        """Find close matching movie titles using difflib matching (Notebook cell 23)."""
        clean_query = query.strip()
        if not clean_query:
            return []

        # First check case-insensitive exact match
        lower_query = clean_query.lower()
        exact_matches = [
            t for t in self.movie_name_list
            if t.lower() == lower_query
        ]
        if exact_matches:
            return exact_matches

        # Then use difflib with standard cutoff (matching notebook default)
        matches = difflib.get_close_matches(clean_query, self.movie_name_list, n=n, cutoff=cutoff)
        return matches

    def get_movie_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Look up movie details by exact title."""
        matches = self.df[self.df["title"] == title]
        if not matches.empty:
            return self._row_to_dict(matches.iloc[0])
        return None

    def get_movie_by_id(self, movie_id: Any) -> Optional[Dict[str, Any]]:
        """Look up movie details by ID or index."""
        # Try numeric ID
        try:
            int_id = int(movie_id)
            match_id = self.df[self.df["id"] == int_id]
            if not match_id.empty:
                return self._row_to_dict(match_id.iloc[0])
        except (ValueError, TypeError):
            pass

        # Try string ID or index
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
    def get_personalized_home_recommendations(
        self,
        memory_manager,
        top_n: int = 15,
    ) -> List[Dict[str, Any]]:
        """Compute personalized home page recommendations from Watched & Watchlist history.
        
        Formula:
            final_score = 0.75 * weighted_sim + 0.15 * norm_profile_affinity + 0.10 * norm_rating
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

        if not seeds:
            return []

        total_seed_weight = sum(s["weight"] for s in seeds)
        num_movies = len(self.df)

        # 1. Vector Similarity Aggregation
        weighted_sim = np.zeros(num_movies, dtype=float)
        for s in seeds:
            weighted_sim += s["weight"] * self.similarity[s["index"]]
        weighted_sim /= total_seed_weight

        # 2. Profile Affinity Boost
        profile = memory_manager.get_user_profile()
        fav_genres = profile.get("favorite_genres", {})
        fav_directors = profile.get("favorite_directors", {})
        fav_actors = profile.get("favorite_actors", {})

        profile_scores = np.zeros(num_movies, dtype=float)
        has_profile_data = bool(fav_genres or fav_directors or fav_actors)

        if has_profile_data:
            for i in range(num_movies):
                if i in excluded_indices:
                    continue
                g_str = str(self.df.at[i, "genres"])
                d_str = str(self.df.at[i, "director"]).strip()
                c_str = str(self.df.at[i, "cast"]).strip()

                score = 0.0
                if fav_genres:
                    score += sum(fav_genres.get(g, 0) for g in g_str.split())
                if fav_directors and d_str:
                    score += fav_directors.get(d_str, 0) * 2.0
                if fav_actors and c_str:
                    score += sum(fav_actors.get(a, 0) for a in c_str.split()[:3]) * 1.5

                profile_scores[i] = score

            max_profile = profile_scores.max()
            if max_profile > 0:
                profile_scores /= max_profile

        # 3. Normalized rating (0.0 to 1.0)
        norm_ratings = self.df["vote_average"].to_numpy(dtype=float) / 10.0

        # 4. Final blended scoring
        final_scores = (
            0.75 * weighted_sim +
            0.15 * profile_scores +
            0.10 * norm_ratings
        )

        for idx in excluded_indices:
            final_scores[idx] = -1.0

        sorted_indices = np.argsort(final_scores)[::-1]

        recommendations = []
        for idx in sorted_indices:
            if final_scores[idx] <= 0:
                break
            if idx in excluded_indices:
                continue

            # Identify highest individual similarity seed for attribution reason
            best_seed = None
            best_individual_sim = -1.0
            for s in seeds:
                sim_val = self.similarity[s["index"], idx]
                if sim_val > best_individual_sim:
                    best_individual_sim = sim_val
                    best_seed = s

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
        """Generate top N content-based recommendations using the cosine similarity matrix.
        
        Matches Notebook Cells 26 - 29 and 31.
        Returns:
            (selected_movie_dict, list_of_recommended_movie_dicts)
        """
        target_row = None
        target_index = None

        # Check if argument is title or ID
        if isinstance(movie_title_or_id, str):
            # Check exact match
            match = self.df[self.df["title"] == movie_title_or_id]
            if not match.empty:
                target_row = match.iloc[0]
                target_index = int(target_row["index"])
            else:
                # Fuzzy match
                close = self.find_close_matches(movie_title_or_id, n=1)
                if close:
                    match = self.df[self.df["title"] == close[0]]
                    if not match.empty:
                        target_row = match.iloc[0]
                        target_index = int(target_row["index"])

        if target_row is None:
            # Try ID lookup
            target = self.get_movie_by_id(movie_title_or_id)
            if target:
                target_index = target["index"]
                target_row = self.df[self.df["index"] == target_index].iloc[0]

        if target_row is None or target_index is None:
            return None, []

        # Similarity scores list (Notebook cell 27)
        similarity_scores = list(enumerate(self.similarity[target_index]))

        # Sort descending by similarity score (Notebook cell 28)
        sorted_similar = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

        recommendations = []
        for idx, score in sorted_similar:
            if not include_self and idx == target_index:
                continue
            rec_row = self.df[self.df["index"] == idx]
            if not rec_row.empty:
                rec_dict = self._row_to_dict(rec_row.iloc[0])
                rec_dict["similarity_score"] = round(float(score), 4)
                rec_dict["match_percent"] = round(float(score) * 100, 1)
                recommendations.append(rec_dict)
            if len(recommendations) >= top_n:
                break

        return self._row_to_dict(target_row), recommendations

    # ==========================================
    # Helper Serialization
    # ==========================================
    def _row_to_dict(self, row: pd.Series) -> Dict[str, Any]:
        """Convert a dataframe row into a clean dictionary."""
        # Extract release year
        rel_date = str(row.get("release_date", "")).strip()
        release_year = rel_date[:4] if len(rel_date) >= 4 else "N/A"
        overview_text = str(row.get("overview", "")).strip() or "No overview available."
        overview_snippet = (overview_text[:160] + "...") if len(overview_text) > 160 else overview_text

        return {
            "id": int(row.get("id", row.get("index", 0))),
            "index": int(row.get("index", 0)),
            "title": str(row.get("title", "Untitled")),
            "genres": str(row.get("genres", "")).strip(),
            "director": str(row.get("director", "")).strip() or "Unknown",
            "cast": str(row.get("cast", "")).strip() or "N/A",
            "overview": overview_text,
            "overview_snippet": overview_snippet,
            "tagline": str(row.get("tagline", "")).strip(),
            "runtime": float(row.get("runtime", 0.0)) if pd.notnull(row.get("runtime")) else 0.0,
            "vote_average": round(float(row.get("vote_average", 0.0)), 1),
            "vote_count": int(row.get("vote_count", 0)),
            "release_date": rel_date,
            "release_year": release_year,
            "weighted_score": round(float(row.get("weighted_score", 0.0)), 2) if "weighted_score" in row else None,
        }
