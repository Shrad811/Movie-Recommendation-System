"""Unit tests for TMDB Dataset Updater (update_dataset.py)."""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd

from update_dataset import (
    EXPECTED_COLUMNS,
    create_backup,
    discover_movie_ids,
    fetch_movie_detail,
    fetch_with_retry,
    get_dataset_info,
    normalize_tmdb_movie,
    update_dataset,
)


class TestUpdateDataset(unittest.TestCase):
    """Test suite for update_dataset CLI logic and helper functions."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.sample_csv = os.path.join(self.tmpdir.name, "sample_movies.csv")

        # Create a small valid sample CSV
        sample_rows = [
            {
                "index": 0,
                "budget": 200000000,
                "genres": "Action Sci-Fi",
                "homepage": "https://example.com/movie1",
                "id": 101,
                "keywords": "space alien superhero",
                "original_language": "en",
                "original_title": "Cosmic Hero",
                "overview": "A hero saves the cosmos.",
                "popularity": 85.5,
                "production_companies": "[]",
                "production_countries": "[]",
                "release_date": "2015-05-01",
                "revenue": 500000000,
                "runtime": 120.0,
                "spoken_languages": "[]",
                "status": "Released",
                "tagline": "Save the stars.",
                "title": "Cosmic Hero",
                "vote_average": 7.8,
                "vote_count": 5400,
                "cast": "Actor Alpha Actor Beta Actor Gamma",
                "crew": "[]",
                "director": "Director Alpha",
            },
            {
                "index": 1,
                "budget": 150000000,
                "genres": "Drama Romance",
                "homepage": "",
                "id": 102,
                "keywords": "love time destiny",
                "original_language": "en",
                "original_title": "Timeless Love",
                "overview": "Love across centuries.",
                "popularity": 45.2,
                "production_companies": "[]",
                "production_countries": "[]",
                "release_date": "2016-12-25",
                "revenue": 300000000,
                "runtime": 110.0,
                "spoken_languages": "[]",
                "status": "Released",
                "tagline": "Forever and always.",
                "title": "Timeless Love",
                "vote_average": 8.1,
                "vote_count": 3200,
                "cast": "Actor Delta Actor Epsilon",
                "crew": "[]",
                "director": "Director Beta",
            },
        ]
        self.df = pd.DataFrame(sample_rows)[EXPECTED_COLUMNS]
        self.df.to_csv(self.sample_csv, index=False)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_get_dataset_info(self):
        """Verify inspection of dataset returns correct IDs, max date, and max index."""
        df, existing_ids, max_date, max_index = get_dataset_info(self.sample_csv)
        self.assertEqual(len(df), 2)
        self.assertEqual(existing_ids, {101, 102})
        self.assertEqual(max_date, "2016-12-25")
        self.assertEqual(max_index, 1)

    def test_get_dataset_info_missing_file(self):
        """Verify FileNotFoundError if CSV path is invalid."""
        with self.assertRaises(FileNotFoundError):
            get_dataset_info(os.path.join(self.tmpdir.name, "nonexistent.csv"))

    def test_normalize_tmdb_movie(self):
        """Verify mapping of TMDB API structure into movies.csv schema."""
        raw_tmdb = {
            "id": 201,
            "title": "Future Cyberpunk",
            "original_title": "Future Cyberpunk",
            "original_language": "en",
            "overview": "A cyberpunk thriller in 2077.",
            "tagline": "Wake up, samurai.",
            "release_date": "2024-03-15",
            "runtime": 135,
            "vote_average": 8.4,
            "vote_count": 4500,
            "popularity": 128.4,
            "budget": 180000000,
            "revenue": 650000000,
            "homepage": "https://cyberpunk.example.com",
            "status": "Released",
            "genres": [{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}],
            "keywords": {
                "keywords": [{"id": 1, "name": "ai"}, {"id": 2, "name": "cyborg"}, {"id": 3, "name": "neon"}]
            },
            "credits": {
                "cast": [
                    {"name": "Actor A"},
                    {"name": "Actor B"},
                    {"name": "Actor C"},
                    {"name": "Actor D"},
                    {"name": "Actor E"},
                    {"name": "Actor F"},
                ],
                "crew": [
                    {"name": "Producer Boss", "job": "Producer"},
                    {"name": "Famous Director", "job": "Director"},
                ],
            },
            "production_companies": [{"id": 1, "name": "SciFi Films"}],
            "production_countries": [{"iso_3166_1": "US", "name": "United States"}],
            "spoken_languages": [{"iso_639_1": "en", "name": "English"}],
        }

        row = normalize_tmdb_movie(raw_tmdb, movie_index=2)

        # Check all expected columns exist
        for col in EXPECTED_COLUMNS:
            self.assertIn(col, row)

        self.assertEqual(row["index"], 2)
        self.assertEqual(row["id"], 201)
        self.assertEqual(row["title"], "Future Cyberpunk")
        self.assertEqual(row["genres"], "Action Science Fiction")
        self.assertEqual(row["keywords"], "ai cyborg neon")
        self.assertEqual(row["cast"], "Actor A Actor B Actor C Actor D Actor E")  # Max 5
        self.assertEqual(row["director"], "Famous Director")
        self.assertEqual(row["vote_average"], 8.4)
        self.assertEqual(row["vote_count"], 4500)
        self.assertEqual(row["release_date"], "2024-03-15")

    def test_fetch_with_retry_success(self):
        """Verify successful HTTP request returns JSON payload."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"page": 1, "results": []}
        mock_session.get.return_value = mock_resp

        result = fetch_with_retry(mock_session, "https://api.themoviedb.org/3/test")
        self.assertEqual(result, {"page": 1, "results": []})
        self.assertEqual(mock_session.get.call_count, 1)

    def test_fetch_with_retry_429_backoff(self):
        """Verify 429 response triggers backoff and succeeds on retry."""
        mock_session = MagicMock()

        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "0.01"}

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {"success": True}

        mock_session.get.side_effect = [resp_429, resp_200]

        with patch("time.sleep"):
            result = fetch_with_retry(mock_session, "https://api.themoviedb.org/3/test")
        self.assertEqual(result, {"success": True})
        self.assertEqual(mock_session.get.call_count, 2)

    def test_fetch_with_retry_client_error(self):
        """Verify 404 returns None immediately without wasteful retries."""
        mock_session = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status_code = 404
        mock_session.get.return_value = mock_resp

        result = fetch_with_retry(mock_session, "https://api.themoviedb.org/3/test")
        self.assertIsNone(result)
        self.assertEqual(mock_session.get.call_count, 1)

    @patch("update_dataset.fetch_with_retry")
    def test_discover_movie_ids(self, mock_fetch):
        """Verify movie ID extraction and pagination across multiple pages."""
        mock_session = MagicMock()
        mock_fetch.side_effect = [
            {"page": 1, "total_pages": 2, "results": [{"id": 301}, {"id": 302}]},
            {"page": 2, "total_pages": 2, "results": [{"id": 303}, {"id": 301}]},  # 301 duplicate
        ]

        ids = discover_movie_ids(
            session=mock_session,
            api_key="fake_key",
            start_date="2020-01-01",
            end_date="2026-11-28",
            min_votes=150,
            max_pages=5,
        )
        self.assertEqual(ids, [301, 302, 303])

    def test_create_backup(self):
        """Verify timestamped backup file is generated with exact original content."""
        backup_file = create_backup(self.sample_csv)
        self.assertTrue(os.path.exists(backup_file))
        self.assertIn("sample_movies_backup_", backup_file)

        backup_df = pd.read_csv(backup_file)
        self.assertEqual(len(backup_df), 2)
        self.assertEqual(list(backup_df["id"]), [101, 102])

    @patch("update_dataset.discover_movie_ids")
    @patch("update_dataset.fetch_movie_detail")
    def test_update_dataset_full_flow(self, mock_detail, mock_discover):
        """Verify full end-to-end sync appends new movie and writes backup."""
        # 101 already exists in sample_csv, 201 is new
        mock_discover.return_value = [101, 201]

        mock_detail.return_value = {
            "id": 201,
            "title": "Interstellar Odyssey",
            "original_title": "Interstellar Odyssey",
            "original_language": "en",
            "overview": "A voyage to distant galaxies.",
            "tagline": "Beyond infinity.",
            "release_date": "2023-11-10",
            "runtime": 150,
            "vote_average": 8.7,
            "vote_count": 8200,
            "popularity": 140.0,
            "budget": 200000000,
            "revenue": 850000000,
            "genres": [{"id": 878, "name": "Sci-Fi"}],
            "keywords": {"keywords": [{"id": 1, "name": "black hole"}]},
            "credits": {
                "cast": [{"name": "Space Pilot"}],
                "crew": [{"name": "Visionary Director", "job": "Director"}],
            },
            "production_companies": [],
            "production_countries": [],
            "spoken_languages": [],
            "poster_path": "/odyssey.jpg",
        }

        with patch("src.poster_service._DISK_CACHE", {}) as mock_cache:
            with patch("src.poster_service._save_disk_cache") as mock_save_cache:
                summary = update_dataset(
                    api_key="mock_key",
                    csv_path=self.sample_csv,
                    pages=1,
                    workers=2,
                    dry_run=False,
                )

        self.assertEqual(summary["new_count"], 1)
        self.assertEqual(summary["total_movies"], 3)
        self.assertIsNotNone(summary["backup_created"])

        # Verify CSV updated on disk
        updated_df = pd.read_csv(self.sample_csv)
        self.assertEqual(len(updated_df), 3)
        self.assertEqual(list(updated_df["id"]), [101, 102, 201])
        self.assertEqual(updated_df.iloc[2]["title"], "Interstellar Odyssey")
        self.assertEqual(updated_df.iloc[2]["index"], 2)


if __name__ == "__main__":
    unittest.main()
