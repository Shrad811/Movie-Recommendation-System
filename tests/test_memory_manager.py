"""Unit tests for MemoryManager."""

import os
import tempfile
import unittest
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.memory_manager import MemoryManager
from src.metadata_parser import extract_actors, extract_genres


class TestMemoryManager(unittest.TestCase):
    def setUp(self):
        self.temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
        self.temp_file.close()
        self.memory = MemoryManager(memory_file=self.temp_file.name)

    def tearDown(self):
        if os.path.exists(self.temp_file.name):
            os.remove(self.temp_file.name)

    def test_default_status(self):
        status = self.memory.get_status(19995)
        self.assertEqual(status, "default")
        display = self.memory.get_status_display(19995)
        self.assertEqual(display, "Default")

    def test_set_status_transitions(self):
        # Watchlist
        self.memory.set_status(19995, "Avatar", "watchlist")
        self.assertEqual(self.memory.get_status(19995), "watchlist")
        self.assertEqual(self.memory.get_status_display(19995), "On Watchlist")
        self.assertEqual(len(self.memory.get_watchlist()), 1)
        self.assertEqual(len(self.memory.get_watched()), 0)

        # Watched
        self.memory.set_status(19995, "Avatar", "watched")
        self.assertEqual(self.memory.get_status(19995), "watched")
        self.assertEqual(self.memory.get_status_display(19995), "Watched")
        self.assertEqual(len(self.memory.get_watchlist()), 0)
        self.assertEqual(len(self.memory.get_watched()), 1)

        # Reset to Default
        self.memory.set_status(19995, "Avatar", "default")
        self.assertEqual(self.memory.get_status(19995), "default")
        self.assertEqual(len(self.memory.get_watchlist()), 0)
        self.assertEqual(len(self.memory.get_watched()), 0)

    def test_invalid_status_raises_error(self):
        with self.assertRaises(ValueError):
            self.memory.set_status(19995, "Avatar", "invalid_status")

    def test_persistence_across_instances(self):
        self.memory.set_status(285, "Pirates", "watchlist")
        # Create new manager pointing to same file
        reloaded = MemoryManager(memory_file=self.temp_file.name)
        self.assertEqual(reloaded.get_status(285), "watchlist")
        self.assertEqual(len(reloaded.get_watchlist()), 1)

    def test_profile_affinity_updates(self):
        sample_movie = {
            "genres": "Action Adventure Fantasy Science Fiction",
            "director": "James Cameron",
            "cast": "Sam Worthington Zoe Saldana Sigourney Weaver",
        }
        self.memory.set_status(19995, "Avatar", "watched", movie_data=sample_movie)
        profile = self.memory.get_user_profile()

        # Check genre affinity
        self.assertIn("Action", profile["favorite_genres"])
        self.assertGreater(profile["favorite_genres"]["Action"], 0)

        # Check director affinity
        self.assertIn("James Cameron", profile["favorite_directors"])
        self.assertEqual(profile["favorite_directors"]["James Cameron"], 2)

    def test_interaction_history_logging(self):
        self.memory.log_interaction("search", query="Inception")
        self.memory.log_interaction("view_page", movie_id=27205, query="Inception")
        history = self.memory.data["interaction_history"]
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["action"], "search")
        self.assertEqual(history[1]["action"], "view_page")

    def test_no_double_counting_same_status(self):
        sample_movie = {"genres": "Action", "director": "Nolan", "cast": "Bale"}
        self.memory.set_status(155, "The Dark Knight", "watched", movie_data=sample_movie)
        self.memory.set_status(155, "The Dark Knight", "watched", movie_data=sample_movie)
        profile = self.memory.get_user_profile()
        self.assertEqual(profile["favorite_genres"]["Action"], 2)
        self.assertEqual(profile["favorite_directors"]["Nolan"], 2)

    def test_corrupted_json_fallback_and_reset(self):
        with open(self.temp_file.name, "w", encoding="utf-8") as f:
            f.write("{corrupted_json:::")
        reloaded = MemoryManager(memory_file=self.temp_file.name)
        self.assertEqual(reloaded.get_watchlist(), [])
        self.assertEqual(reloaded.get_watched(), [])

        reloaded.set_status(155, "The Dark Knight", "watched")
        reloaded.reset_memory()
        self.assertEqual(reloaded.get_watched(), [])
        self.assertEqual(reloaded.data["interaction_history"], [])

    def test_extract_actors_and_genres_parsing(self):
        # Space-separated TMDB strings with suffixes, initials, and particles
        cast_str = "Robert Downey Jr. Samuel L. Jackson Jean-Claude Van Damme Benicio del Toro Chris Evans"
        actors = extract_actors(cast_str, max_actors=5)
        self.assertEqual(
            actors,
            [
                "Robert Downey Jr.",
                "Samuel L. Jackson",
                "Jean-Claude Van Damme",
                "Benicio del Toro",
                "Chris Evans",
            ],
        )

        # Comma / pipe delimited strings
        self.assertEqual(extract_actors("Scarlett Johansson, Mark Ruffalo | Chris Hemsworth", max_actors=3), [
            "Scarlett Johansson",
            "Mark Ruffalo",
            "Chris Hemsworth",
        ])

        # Multi-word genres
        self.assertEqual(
            extract_genres("Action Adventure Science Fiction TV Movie"),
            ["Action", "Adventure", "Science Fiction", "TV Movie"],
        )

    def test_profile_migration_fixes_fragmented_names(self):
        sample_movie = {
            "genres": "Action Adventure Science Fiction",
            "director": "Joss Whedon",
            "cast": "Robert Downey Jr. Chris Evans Scarlett Johansson",
        }
        # Simulate legacy corrupted profile
        self.memory.data["movie_states"]["24428"] = {
            "title": "The Avengers",
            "status": "watched",
            "updated_at": "2026-11-28T13:02:51+00:00",
        }
        self.memory.data["user_profile"] = {
            "favorite_genres": {"Action": 2, "Science": 2, "Fiction": 2},
            "favorite_directors": {"Joss Whedon": 2},
            "favorite_actors": {"Robert": 2, "Downey": 2, "Jr.": 2},
        }
        self.memory.save()

        self.assertTrue(self.memory.needs_profile_migration())
        self.memory.rebuild_profile_from_lookup({"24428": sample_movie})
        self.assertFalse(self.memory.needs_profile_migration())

        profile = self.memory.get_user_profile()
        self.assertIn("Science Fiction", profile["favorite_genres"])
        self.assertNotIn("Science", profile["favorite_genres"])
        self.assertEqual(profile["favorite_actors"], {
            "Robert Downey Jr.": 2,
            "Chris Evans": 2,
            "Scarlett Johansson": 2,
        })


if __name__ == "__main__":
    unittest.main()
