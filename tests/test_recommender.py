"""Unit tests for MovieRecommender engine verifying notebook parity."""

import os
import unittest
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile
from unittest.mock import patch
from src.memory_manager import MemoryManager
from src.recommender import MovieRecommender


class TestMovieRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Initialize recommender (uses cached similarity matrix if built)
        cls.recommender = MovieRecommender()

    def test_dataset_loaded_properly(self):
        self.assertGreaterEqual(len(self.recommender.df), 4803)
        self.assertIn("title", self.recommender.df.columns)
        self.assertIn("genres", self.recommender.df.columns)
        self.assertIn("vote_average", self.recommender.df.columns)

    def test_imdb_top_rated_movies(self):
        top_movies = self.recommender.get_top_rated_movies(top_n=10, percentile=0.80)
        self.assertEqual(len(top_movies), 10)

        # Ensure sorted descending by weighted score
        scores = [m["weighted_score"] for m in top_movies]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # Check essential metadata keys present
        first = top_movies[0]
        for key in ["id", "title", "release_year", "genres", "vote_average", "weighted_score"]:
            self.assertIn(key, first)

    def test_difflib_matching(self):
        # Case insensitive exact match
        matches = self.recommender.find_close_matches("iron man")
        self.assertIn("Iron Man", matches)

        # Substring / partial match
        spider_matches = self.recommender.find_close_matches("Spider-Man 3")
        self.assertIn("Spider-Man 3", spider_matches)

    def test_recommendations_parity_iron_man(self):
        # Test recommendation query for 'Iron Man' (Notebook Cell 31)
        target, recs = self.recommender.get_recommendations("Iron Man", top_n=10)
        self.assertIsNotNone(target)
        self.assertEqual(target["title"], "Iron Man")
        self.assertEqual(len(recs), 10)

        rec_titles = [r["title"] for r in recs]
        # In notebook cell 31, top recommendations include Iron Man 2, Iron Man 3, Avengers
        self.assertTrue(
            "Iron Man 2" in rec_titles or "Iron Man 3" in rec_titles or "The Avengers" in rec_titles
        )

    def test_recommendations_parity_spider_man(self):
        # Test recommendation query for 'Spider-Man 3' (Notebook Cell 28/29)
        target, recs = self.recommender.get_recommendations("Spider-Man 3", top_n=5)
        self.assertIsNotNone(target)
        self.assertEqual(target["title"], "Spider-Man 3")

        rec_titles = [r["title"] for r in recs]
        self.assertTrue("Spider-Man 2" in rec_titles or "Spider-Man" in rec_titles)

    def test_edge_case_unknown_movie(self):
        target, recs = self.recommender.get_recommendations("ZzZzQqwWkK123456789NonExistent", top_n=5)
        self.assertIsNone(target)
        self.assertEqual(len(recs), 0)

    # ==========================================
    # Multi-Match Search (search_movies) Tests
    # ==========================================
    def test_search_movies_limit_cap(self):
        # Searching a common keyword should return up to the limit (15)
        results = self.recommender.search_movies("man", limit=15)
        self.assertEqual(len(results), 15)
        # Default limit should also be 15
        default_results = self.recommender.search_movies("man")
        self.assertEqual(len(default_results), 15)

    def test_search_movies_priority_ranking(self):
        # Exact match 'Avatar' must be the first result
        results = self.recommender.search_movies("Avatar", limit=10)
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["title"], "Avatar")

        # Prefix / popular match 'The Dark Knight'
        bat_results = self.recommender.search_movies("Dark Knight", limit=10)
        titles = [r["title"] for r in bat_results]
        self.assertTrue(any("The Dark Knight" in t for t in titles))

    def test_search_movies_fuzzy_fallback(self):
        # Misspelled query 'Iorn Man' should fall back to fuzzy match and find 'Iron Man'
        results = self.recommender.search_movies("Iorn Man", limit=10)
        titles = [r["title"] for r in results]
        self.assertTrue(any("Iron Man" in t for t in titles))

    def test_search_movies_empty_query(self):
        self.assertEqual(self.recommender.search_movies(""), [])
        self.assertEqual(self.recommender.search_movies("   "), [])

    def test_search_movies_metadata_fields(self):
        results = self.recommender.search_movies("Interstellar", limit=5)
        self.assertGreater(len(results), 0)
        first = results[0]
        for field in ["id", "title", "release_date", "release_year", "genres", "director", "vote_average", "overview", "overview_snippet"]:
            self.assertIn(field, first)

    # ==============================================================
    # Personalized Home Page Recommendations Tests
    # ==============================================================
    def test_personalized_home_recommendations_cold_start(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
            tmp_path = tmp.name
        try:
            empty_mem = MemoryManager(memory_file=tmp_path)
            recs = self.recommender.get_personalized_home_recommendations(empty_mem, top_n=15)
            self.assertEqual(recs, [])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_personalized_home_recommendations_with_watched_seed(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
            tmp_path = tmp.name
        try:
            mem = MemoryManager(memory_file=tmp_path)
            # Find Iron Man
            iron_man = self.recommender.get_movie_by_title("Iron Man")
            self.assertIsNotNone(iron_man)
            mem.set_status(iron_man["id"], "Iron Man", "watched", movie_data=iron_man)

            recs = self.recommender.get_personalized_home_recommendations(mem, top_n=10)
            self.assertEqual(len(recs), 10)

            # Seed movie must NOT be in recommendations
            rec_ids = [r["id"] for r in recs]
            self.assertNotIn(iron_man["id"], rec_ids)

            # Attribution reason must reference watched Iron Man
            first_rec = recs[0]
            self.assertTrue(first_rec["reason"].startswith("Because you watched"))
            self.assertIn("Iron Man", first_rec["reason"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_personalized_home_recommendations_with_watchlist_seed(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json") as tmp:
            tmp_path = tmp.name
        try:
            mem = MemoryManager(memory_file=tmp_path)
            # Find Avatar
            avatar = self.recommender.get_movie_by_title("Avatar")
            self.assertIsNotNone(avatar)
            mem.set_status(avatar["id"], "Avatar", "watchlist", movie_data=avatar)

            recs = self.recommender.get_personalized_home_recommendations(mem, top_n=10)
            self.assertGreater(len(recs), 0)

            # Seed movie must NOT be in recommendations
            rec_ids = [r["id"] for r in recs]
            self.assertNotIn(avatar["id"], rec_ids)

            # Attribution reason must mention watchlist
            first_rec = recs[0]
            self.assertTrue("on your Watchlist" in first_rec["reason"])
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_cache_invalidation_when_dataset_updated(self):
        """Verify TF-IDF matrix is automatically rebuilt when dataset row count or mtime changes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv = os.path.join(tmpdir, "test_movies.csv")
            tmp_cache = os.path.join(tmpdir, "test_similarity.npz")

            # 1. Create initial 2-row dataset
            sub_df = self.recommender.df.head(2).copy()
            sub_df.to_csv(tmp_csv, index=False)

            with patch("src.recommender.SIMILARITY_CACHE_FILE", tmp_cache):
                rec1 = MovieRecommender(csv_path=tmp_csv, use_cache=True)
                self.assertEqual(rec1.similarity.shape, (2, 2))
                self.assertTrue(os.path.exists(tmp_cache))

                # 2. Append a 3rd movie to CSV
                sub_df_expanded = self.recommender.df.head(3).copy()
                sub_df_expanded.to_csv(tmp_csv, index=False)

                # Ensure mtime is newer
                new_time = os.path.getmtime(tmp_cache) + 10
                os.utime(tmp_csv, (new_time, new_time))

                # 3. Next initialization must recompute similarity matrix
                rec2 = MovieRecommender(csv_path=tmp_csv, use_cache=True)
                self.assertEqual(rec2.similarity.shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
