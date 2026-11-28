"""Unit tests for TMDB Poster Service."""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import src.poster_service as ps


class TestPosterService(unittest.TestCase):
    """Test suite for poster_service functions and caching logic."""

    def setUp(self):
        # Clear Streamlit cache if applicable
        if hasattr(ps.get_poster_url, "clear"):
            ps.get_poster_url.clear()
        # Backup original disk cache
        self.original_cache = dict(ps._DISK_CACHE)

    def tearDown(self):
        if hasattr(ps.get_poster_url, "clear"):
            ps.get_poster_url.clear()
        # Restore original disk cache
        ps._DISK_CACHE.clear()
        ps._DISK_CACHE.update(self.original_cache)

    def test_placeholder_url_formatting(self):
        """Verify placeholder URLs have correct dimensions, dark theme, and URL-encoding."""
        url = ps.get_placeholder_url("The Matrix")
        self.assertIn("500x750", url)
        self.assertIn("1e1e2e", url)
        self.assertIn("The%20Matrix", url)

        # Empty or whitespace title fallback
        empty_url = ps.get_placeholder_url("")
        self.assertIn("No%20Poster", empty_url)

        space_url = ps.get_placeholder_url("   ")
        self.assertIn("No%20Poster", space_url)

    def test_api_key_detection(self):
        """Verify detection of TMDB API key from environment."""
        with patch.dict(os.environ, {"TMDB_API_KEY": "test_env_key_12345"}):
            self.assertEqual(ps.get_tmdb_api_key(), "test_env_key_12345")
            self.assertTrue(ps.is_api_key_configured())

        with patch.dict(os.environ, {"TMDB_API_KEY": ""}):
            with patch("streamlit.secrets", {}, create=True):
                self.assertFalse(ps.is_api_key_configured())

    def test_poster_url_disk_cache_hit(self):
        """Verify cached URL is returned immediately without network call."""
        ps._DISK_CACHE["999999"] = "https://image.tmdb.org/t/p/w500/cached_sample.jpg"

        with patch("requests.get") as mock_get:
            result = ps.get_poster_url(999999, "Cached Movie")
            self.assertEqual(result, "https://image.tmdb.org/t/p/w500/cached_sample.jpg")
            mock_get.assert_not_called()

    def test_poster_url_fallback_when_no_api_key(self):
        """Verify graceful fallback to placeholder when no TMDB API key is configured."""
        ps._DISK_CACHE.pop("888888", None)

        with patch("src.poster_service.get_tmdb_api_key", return_value=""):
            with patch("requests.get") as mock_get:
                result = ps.get_poster_url(888888, "Iron Man")
                self.assertIn("500x750", result)
                self.assertIn("Iron%20Man", result)
                mock_get.assert_not_called()

    @patch("src.poster_service.get_tmdb_api_key", return_value="fake_api_key")
    @patch("requests.get")
    def test_poster_url_successful_fetch(self, mock_get, mock_key):
        """Verify successful TMDB API call formats URL and stores in cache."""
        ps._DISK_CACHE.pop("777777", None)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"poster_path": "/real_movie_poster.jpg"}
        mock_get.return_value = mock_resp

        result = ps.get_poster_url(777777, "Sample Title")
        expected_url = "https://image.tmdb.org/t/p/w500/real_movie_poster.jpg"
        self.assertEqual(result, expected_url)
        self.assertEqual(ps._DISK_CACHE.get("777777"), expected_url)

    @patch("src.poster_service.get_tmdb_api_key", return_value="fake_api_key")
    @patch("requests.get")
    def test_poster_url_handles_network_error_gracefully(self, mock_get, mock_key):
        """Verify network errors or timeouts result in clean fallback without crashing."""
        ps._DISK_CACHE.pop("666666", None)

        mock_get.side_effect = Exception("Connection timed out")

        result = ps.get_poster_url(666666, "Timeout Film")
        self.assertIn("500x750", result)
        self.assertIn("Timeout%20Film", result)

    @patch("src.poster_service.get_tmdb_api_key", return_value="fake_api_key")
    @patch("requests.get")
    def test_poster_url_null_poster_path(self, mock_get, mock_key):
        """Verify 200 response with null poster_path falls back cleanly."""
        ps._DISK_CACHE.pop("555555", None)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"poster_path": None}
        mock_get.return_value = mock_resp

        result = ps.get_poster_url(555555, "No Image Film")
        self.assertIn("500x750", result)
        self.assertIn("No%20Image%20Film", result)

    def test_disk_cache_load_and_save(self):
        """Verify disk cache JSON serialization and loading."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test_cache.json")
            sample_data = {"123": "https://image.tmdb.org/t/p/w500/test.jpg"}

            # Write sample cache
            with open(test_file, "w", encoding="utf-8") as f:
                json.dump(sample_data, f)

            with patch("src.poster_service.POSTER_CACHE_FILE", test_file):
                ps._load_disk_cache()
                self.assertEqual(ps._DISK_CACHE.get("123"), "https://image.tmdb.org/t/p/w500/test.jpg")

                # Test saving
                ps._DISK_CACHE["456"] = "https://image.tmdb.org/t/p/w500/test2.jpg"
                ps._save_disk_cache()

                with open(test_file, "r", encoding="utf-8") as f:
                    reloaded = json.load(f)
                self.assertEqual(reloaded.get("456"), "https://image.tmdb.org/t/p/w500/test2.jpg")

    @patch("src.poster_service.get_tmdb_api_key", return_value="fake_api_key")
    @patch("requests.get")
    def test_prefetch_posters_concurrent(self, mock_get, mock_key):
        """Verify batch prefetch_posters fetches uncached IDs concurrently and saves once."""
        ps._DISK_CACHE.pop("10001", None)
        ps._DISK_CACHE.pop("10002", None)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"poster_path": "/batch_poster.jpg"}
        mock_get.return_value = mock_resp

        with patch("src.poster_service._save_disk_cache") as mock_save:
            ps.prefetch_posters([{"id": 10001}, {"id": 10002}], max_workers=2)
            self.assertEqual(ps._DISK_CACHE.get("10001"), "https://image.tmdb.org/t/p/w500/batch_poster.jpg")
            self.assertEqual(ps._DISK_CACHE.get("10002"), "https://image.tmdb.org/t/p/w500/batch_poster.jpg")
            mock_save.assert_called_once()


if __name__ == "__main__":
    unittest.main()
