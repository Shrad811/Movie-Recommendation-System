"""Interactive & Scriptable CLI Entry Point for Movie Recommendation System."""

import argparse
import os
import sys
from typing import Dict, List, Optional

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import __version__
from src.memory_manager import MemoryManager
from src.metadata_parser import extract_actors, extract_genres
from src.recommender import MovieRecommender


class MovieAppCLI:
    """Terminal-based Movie Recommendation Application with screen-reader-friendly plain mode."""

    def __init__(self, plain: bool = False):
        self.plain = plain or bool(os.getenv("NO_COLOR")) or bool(os.getenv("CINEMATCH_PLAIN"))
        self._say(f"{self._icon('🎬 ', '')}Initializing Movie Recommendation Engine and User Memory...")
        self.memory = MemoryManager()
        self.recommender = MovieRecommender()
        self._say(f"{self._icon('✅ ', '[OK] ')}Ready!\n")

    def _icon(self, emoji: str, fallback: str = "") -> str:
        """Return emoji when rich output is enabled, or accessible plain fallback."""
        return fallback if self.plain else emoji

    @staticmethod
    def _say(message: str = "") -> None:
        print(message)

    def _rule(self, char: str = "-", width: int = 80) -> None:
        """Print a visual divider, keeping it brief in plain/screen-reader mode."""
        if self.plain:
            print("---")
        else:
            print(char * width)

    def _prompt(self, text: str) -> str:
        """Read user input safely without trailing symbol noise in plain mode."""
        prefix = "> " if self.plain else "👉 "
        return input(f"{prefix}{text}").strip()

    @staticmethod
    def _truncate(text: str, max_len: int) -> str:
        """Truncate display text cleanly to ``max_len`` characters."""
        if len(text) <= max_len:
            return text
        return text[: max(1, max_len - 2)] + ".."

    def run(self) -> None:
        """Main interactive application loop."""
        while True:
            self._render_home_page()
            try:
                choice = self._prompt("Enter command or movie # (type 'help' for commands): ")
            except (KeyboardInterrupt, EOFError):
                self._say(f"\n{self._icon('👋 ', '')}Exiting CineMatch. Enjoy your films!")
                break

            if not choice:
                continue

            lower_choice = choice.lower()
            if lower_choice in {"q", "quit", "exit"}:
                self._say(f"\n{self._icon('👋 ', '')}Thank you for using CineMatch. Enjoy your films!\n")
                break
            elif lower_choice in {"h", "help", "?"}:
                self._render_help_page()
            elif lower_choice == "watchlist":
                self._render_watchlist_page()
            elif lower_choice == "watched":
                self._render_watched_page()
            elif lower_choice == "profile":
                self._render_profile_page()
            elif lower_choice == "reset":
                self._handle_reset_memory()
            elif lower_choice.startswith("search ") or lower_choice == "search":
                query = choice[7:].strip() if lower_choice.startswith("search ") else self._prompt("Enter search query: ")
                self._handle_search(query)
            elif lower_choice.startswith("p") and lower_choice[1:].isdigit():
                p_idx = int(lower_choice[1:])
                personalized = self.recommender.get_personalized_home_recommendations(self.memory, top_n=5)
                if 1 <= p_idx <= len(personalized):
                    self._render_movie_detail_page(personalized[p_idx - 1]["id"])
                else:
                    self._say(f"{self._icon('❌ ', '[Error] ')}Invalid personalized recommendation number.")
            elif choice.isdigit():
                idx = int(choice)
                top_movies = self.recommender.get_top_rated_movies(15)
                if 1 <= idx <= len(top_movies):
                    self._render_movie_detail_page(top_movies[idx - 1]["id"])
                else:
                    self._say(f"{self._icon('❌ ', '[Error] ')}Invalid selection. Choose between 1 and {len(top_movies)}.")
            else:
                self._handle_search(choice)

    # ==========================================
    # One-Shot Non-Interactive Commands
    # ==========================================
    def print_top_rated(self, top_n: int = 15) -> None:
        """Print top-rated movies non-interactively."""
        top_movies = self.recommender.get_top_rated_movies(top_n=top_n)
        self._say(f"\nTop {len(top_movies)} Rated Movies (IMDb Weighted Formula):")
        self._rule()
        for i, m in enumerate(top_movies, 1):
            status = self.memory.get_status_display(m["id"])
            self._say(f"{i:>2}. {m['title']} ({m['release_year']}) | {m['vote_average']}/10 | [{status}] | {m['genres']}")

    def print_search_results(self, query: str, limit: int = 15) -> None:
        """Print search matches non-interactively."""
        matches = self.recommender.search_movies(query, limit=limit)
        if not matches:
            self._say(f"No movies found matching '{query}'.")
            return
        self._say(f"\nSearch Results for '{query}' ({len(matches)} match(es)):")
        self._rule()
        for i, m in enumerate(matches, 1):
            self._say(
                f"{i:>2}. {m['title']} ({m['release_year']}) | {m['vote_average']}/10 | "
                f"Director: {m['director']} | Genres: {m['genres']}"
            )

    def print_recommendations(self, title_or_id: str, top_n: int = 10) -> None:
        """Print content-based recommendations for a movie non-interactively."""
        target, recs = self.recommender.get_recommendations(title_or_id, top_n=top_n)
        if not target:
            self._say(f"Movie '{title_or_id}' not found.")
            return
        self._say(f"\nMovies similar to {target['title']} ({target['release_year']}):")
        self._rule()
        for i, rec in enumerate(recs, 1):
            self._say(
                f"{i:>2}. {rec['title']} ({rec['release_year']}) — {rec['match_percent']}% match "
                f"| {rec['vote_average']}/10 | {rec['genres']}"
            )

    # ==========================================
    # 1. Home Page View
    # ==========================================
    def _render_home_page(self) -> None:
        """Display Home Page with Personalized Shelf and IMDb Top-Rated Discovery."""
        top_movies = self.recommender.get_top_rated_movies(15)
        watchlist_count = len(self.memory.get_watchlist())
        watched_count = len(self.memory.get_watched())

        self._say("")
        self._rule("=")
        self._say(f"{self._icon('🎬 ', '')}CINEMATCH — MOVIE RECOMMENDATION SYSTEM")
        self._rule("=")
        self._say(
            f"{self._icon('📌 ', '')}Watchlist: {watchlist_count} saved | "
            f"{self._icon('👁️  ', '')}Watched: {watched_count} movies"
        )

        personalized = self.recommender.get_personalized_home_recommendations(self.memory, top_n=5)
        if personalized:
            self._rule()
            self._say(f"{self._icon('✨ ', '')}RECOMMENDED FOR YOU (Inferred from Watched & Watchlist):")
            self._say(f"{'Cmd':<5} {'Title':<30} {'Year':<6} {'Rating':<8} {'Reason'}")
            self._rule()
            for i, p in enumerate(personalized, 1):
                p_title = self._truncate(p["title"], 30)
                self._say(
                    f"p{i:<4} {p_title:<30} {p['release_year']:<6} {p['vote_average']:<8} "
                    f"{self._icon('💡 ', '')}{p['reason']}"
                )

        self._rule()
        self._say(f"{self._icon('🔥 ', '')}TOP RATED DISCOVERY (IMDb Weighted Formula):")
        self._say(f"{'#':<4} {'Title':<34} {'Year':<6} {'Rating':<8} {'Status':<16} {'Genres'}")
        self._rule()

        for i, m in enumerate(top_movies, 1):
            status = self.memory.get_status_display(m["id"])
            title_trunc = self._truncate(m["title"], 34)
            genres_trunc = self._truncate(m["genres"], 22)
            self._say(f"{i:<4} {title_trunc:<34} {m['release_year']:<6} {m['vote_average']:<8} [{status}] {genres_trunc}")

        self._rule()
        self._say("Commands: [1-15] Open movie | [p1-p5] Open pick | search <title> | watchlist | watched | profile | help | quit")

    def _render_help_page(self) -> None:
        """Display interactive CLI help reference."""
        self._say("\nAvailable Commands:")
        self._rule()
        self._say("  1 - 15         Open details for a Top-Rated Discovery movie")
        self._say("  p1 - p5        Open details for a Personalized Recommendation")
        self._say("  search <query> Search movies by exact, prefix, substring, or fuzzy title")
        self._say("  watchlist      Browse and manage movies saved on your Watchlist")
        self._say("  watched        View your Watched movie history")
        self._say("  profile        Inspect your learned Genre, Director, and Actor affinities")
        self._say("  reset          Clear all user memory (with confirmation)")
        self._say("  quit / q       Exit the application")
        try:
            input("\nPress Enter to return...")
        except (KeyboardInterrupt, EOFError):
            pass

    # ==========================================
    # 2. Movie Detail Page & 3-State Tracking
    # ==========================================
    def _render_movie_detail_page(self, movie_id: int) -> None:
        """Dedicated Movie Page with metadata, 3-state controls, and similar movies."""
        target, recommendations = self.recommender.get_recommendations(movie_id, top_n=10)
        if not target:
            self._say(f"{self._icon('❌ ', '[Error] ')}Movie not found.")
            return

        self.memory.log_interaction(action="view_page", movie_id=target["id"], query=target["title"])

        while True:
            curr_status = self.memory.get_status_display(target["id"])
            parsed_genres = ", ".join(extract_genres(target["genres"])) or "N/A"
            parsed_cast = ", ".join(extract_actors(target["cast"], max_actors=5)) or "N/A"

            self._say("")
            self._rule("#")
            self._say(f"{self._icon('🎬 ', '')}{target['title'].upper()} ({target['release_year']})")
            if target.get("tagline"):
                self._say(f"   \"{target['tagline']}\"")
            self._rule("#")
            self._say(f"Rating         : {target['vote_average']}/10 ({target['vote_count']:,} votes)")
            self._say(f"Genres         : {parsed_genres}")
            self._say(f"Director       : {target['director']}")
            self._say(f"Top Cast       : {parsed_cast}")
            self._say(f"Runtime        : {target.get('runtime_display', 'Runtime N/A')}")
            self._say(f"Current Status : [{curr_status.upper()}]")
            self._say(f"\nOverview:\n{target['overview']}\n")

            self._rule()
            self._say(f"TOP RECOMMENDATIONS FOR '{target['title']}':")
            self._rule()
            for i, rec in enumerate(recommendations, 1):
                rec_status = self.memory.get_status_display(rec["id"])
                self._say(f"  {i:>2}. {rec['title']} ({rec['release_year']}) - Match: {rec['match_percent']}% [{rec_status}]")

            self._say("\nAction Menu:")
            self._say("  [1] Mark as Watched")
            self._say("  [2] Add to Watchlist")
            self._say("  [3] Reset to Default (Unmarked)")
            self._say("  [r1-r10] Open recommended movie (e.g., 'r1')")
            self._say("  [b] Back")

            try:
                act = self._prompt("Select action: ").lower()
            except (KeyboardInterrupt, EOFError):
                break

            if act == "1":
                self.memory.set_status(target["id"], target["title"], "watched", movie_data=target)
                self._say(f"{self._icon('✅ ', '[OK] ')}Marked '{target['title']}' as WATCHED.")
            elif act == "2":
                self.memory.set_status(target["id"], target["title"], "watchlist", movie_data=target)
                self._say(f"{self._icon('✅ ', '[OK] ')}Added '{target['title']}' to your WATCHLIST.")
            elif act == "3":
                self.memory.set_status(target["id"], target["title"], "default", movie_data=target)
                self._say(f"{self._icon('✅ ', '[OK] ')}Status for '{target['title']}' reset to DEFAULT.")
            elif act.startswith("r") and act[1:].isdigit():
                rec_idx = int(act[1:])
                if 1 <= rec_idx <= len(recommendations):
                    self._render_movie_detail_page(recommendations[rec_idx - 1]["id"])
                    break
                self._say(f"{self._icon('❌ ', '[Error] ')}Invalid recommendation number.")
            elif act in {"b", "back", "h", "home"}:
                break
            else:
                self._say(f"{self._icon('❌ ', '[Error] ')}Invalid option. Try again.")

    # ==========================================
    # 3. Search Flow
    # ==========================================
    def _handle_search(self, query: str) -> None:
        """Handle multi-match search with selectable results."""
        if not query:
            self._say(f"{self._icon('⚠️ ', '[Notice] ')}Please enter a movie title to search.")
            return

        self.memory.log_interaction(action="search", query=query)
        matches = self.recommender.search_movies(query, limit=15)

        if not matches:
            self._say(f"{self._icon('❌ ', '')}No movies found matching '{query}'. Please try another search term.")
            return

        self._say(f"\nSearch Results for '{query}' ({len(matches)} match(es), max 15):")
        self._say(f"{'#':<4} {'Title':<34} {'Year':<6} {'Rating':<8} {'Status':<14} {'Director':<18} {'Genres'}")
        self._rule("-", width=105)

        for i, movie in enumerate(matches, 1):
            status = self.memory.get_status_display(movie["id"])
            title_trunc = self._truncate(movie["title"], 34)
            director_trunc = self._truncate(movie["director"], 18)
            genres_trunc = self._truncate(movie["genres"], 22)
            self._say(
                f"{i:<4} {title_trunc:<34} {movie['release_year']:<6} {movie['vote_average']:<8} "
                f"[{status:<10}] {director_trunc:<18} {genres_trunc}"
            )

        self._rule("-", width=105)
        try:
            sel = self._prompt(f"Select movie number (1-{len(matches)}) to view details (or 'b' to go back): ")
        except (KeyboardInterrupt, EOFError):
            return
        if sel.isdigit() and 1 <= int(sel) <= len(matches):
            self._render_movie_detail_page(matches[int(sel) - 1]["id"])

    # ==========================================
    # 4. Watchlist, Watched & Profile Views
    # ==========================================
    def _render_watchlist_page(self) -> None:
        """Display movies on user's Watchlist."""
        watchlist = self.memory.get_watchlist()
        self._say("")
        self._rule("=")
        self._say(f"{self._icon('📌 ', '')}MY WATCHLIST")
        self._rule("=")
        if not watchlist:
            self._say("Your watchlist is currently empty. Add movies using option [2] on any movie page.")
            try:
                input("\nPress Enter to return...")
            except (KeyboardInterrupt, EOFError):
                pass
            return

        for i, item in enumerate(watchlist, 1):
            movie = self.recommender.get_movie_by_id(item["movie_id"])
            yr = movie["release_year"] if movie else "N/A"
            genres = movie["genres"] if movie else ""
            self._say(f"{i:<3} {item['title']} ({yr}) - {genres}")

        self._rule()
        try:
            choice = self._prompt("Select movie # to open (or 'b' to go back): ")
        except (KeyboardInterrupt, EOFError):
            return
        if choice.isdigit() and 1 <= int(choice) <= len(watchlist):
            self._render_movie_detail_page(watchlist[int(choice) - 1]["movie_id"])

    def _render_watched_page(self) -> None:
        """Display movies marked as Watched."""
        watched = self.memory.get_watched()
        self._say("")
        self._rule("=")
        self._say(f"{self._icon('👁️ ', '')}WATCHED MOVIES")
        self._rule("=")
        if not watched:
            self._say("You haven't marked any movies as watched yet.")
            try:
                input("\nPress Enter to return...")
            except (KeyboardInterrupt, EOFError):
                pass
            return

        for i, item in enumerate(watched, 1):
            movie = self.recommender.get_movie_by_id(item["movie_id"])
            rating = f"{movie['vote_average']}/10" if movie else "N/A"
            self._say(f"{i:<3} {item['title']} (Rating: {rating}) - Marked: {item['updated_at'][:10]}")

        self._rule()
        try:
            choice = self._prompt("Select movie # to open (or 'b' to go back): ")
        except (KeyboardInterrupt, EOFError):
            return
        if choice.isdigit() and 1 <= int(choice) <= len(watched):
            self._render_movie_detail_page(watched[int(choice) - 1]["movie_id"])

    def _render_profile_page(self) -> None:
        """Display user taste profile affinities."""
        profile = self.memory.get_user_profile()
        genres = sorted(profile.get("favorite_genres", {}).items(), key=lambda x: x[1], reverse=True)[:5]
        directors = sorted(profile.get("favorite_directors", {}).items(), key=lambda x: x[1], reverse=True)[:5]
        actors = sorted(profile.get("favorite_actors", {}).items(), key=lambda x: x[1], reverse=True)[:5]

        self._say("")
        self._rule("=")
        self._say(f"{self._icon('🧬 ', '')}PERSONALIZED TASTE PROFILE")
        self._rule("=")
        self._say("Based on your Watched and Watchlist interactions:")

        sections = [
            ("Top Favorite Genres", genres),
            ("Top Favorite Directors", directors),
            ("Top Favorite Actors", actors),
        ]
        for heading, entries in sections:
            self._say(f"\n{heading}:")
            if entries:
                for label, score in entries:
                    self._say(f"  - {label} (affinity weight: {score})")
            else:
                self._say("  (None recorded yet)")

        try:
            input("\nPress Enter to return...")
        except (KeyboardInterrupt, EOFError):
            pass

    def _handle_reset_memory(self) -> None:
        """Prompt for confirmation before clearing persistent user memory."""
        try:
            confirm = self._prompt("Reset all Watched, Watchlist, and Taste Profile data? Type 'yes' to confirm: ")
        except (KeyboardInterrupt, EOFError):
            return
        if confirm.lower() == "yes":
            self.memory.reset_memory()
            self._say(f"{self._icon('✅ ', '[OK] ')}User memory has been reset.")
        else:
            self._say("Reset cancelled.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser supporting both interactive and one-shot modes."""
    parser = argparse.ArgumentParser(
        description="CineMatch CLI: Content-based movie recommender with persistent taste memory."
    )
    parser.add_argument("--version", action="version", version=f"CineMatch {__version__}")
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Accessible plain-text output without emojis or decorative banner lines (also honors NO_COLOR).",
    )
    parser.add_argument("--search", type=str, metavar="QUERY", help="Search movies non-interactively and exit.")
    parser.add_argument("--recommend", type=str, metavar="TITLE_OR_ID", help="Print recommendations for a movie and exit.")
    parser.add_argument("--top", type=int, metavar="N", help="Print top N IMDb-weighted movies and exit.")
    parser.add_argument("--limit", type=int, default=10, help="Number of results for --search / --recommend (default: 10).")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cli = MovieAppCLI(plain=args.plain)

    if args.search is not None:
        cli.print_search_results(args.search, limit=args.limit)
    elif args.recommend is not None:
        cli.print_recommendations(args.recommend, top_n=args.limit)
    elif args.top is not None:
        cli.print_top_rated(top_n=args.top)
    else:
        cli.run()


if __name__ == "__main__":
    main()
