"""Interactive CLI Entry Point for Movie Recommendation System."""

import os
import sys

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.memory_manager import MemoryManager
from src.recommender import MovieRecommender


class MovieAppCLI:
    """Terminal-based interactive Movie Recommendation Application."""

    def __init__(self):
        print("🎬 Initializing Movie Recommendation Engine and User Memory...")
        self.memory = MemoryManager()
        self.recommender = MovieRecommender()
        print("✅ Ready!\n")

    def run(self) -> None:
        """Main application loop."""
        while True:
            self._render_home_page()
            choice = input("\n👉 Enter command or movie #: ").strip()

            if not choice:
                continue

            lower_choice = choice.lower()
            if lower_choice in {"q", "quit", "exit"}:
                print("\n👋 Thank you for using Movie Recommendation System. Enjoy your films!\n")
                break
            elif lower_choice == "watchlist":
                self._render_watchlist_page()
            elif lower_choice == "watched":
                self._render_watched_page()
            elif lower_choice == "profile":
                self._render_profile_page()
            elif lower_choice.startswith("search ") or lower_choice == "search":
                query = choice[7:].strip() if lower_choice.startswith("search ") else input("Enter search query: ").strip()
                self._handle_search(query)
            elif choice.startswith("p") and choice[1:].isdigit():
                # Select movie from personalized list
                p_idx = int(choice[1:])
                personalized = self.recommender.get_personalized_home_recommendations(self.memory, top_n=5)
                if 1 <= p_idx <= len(personalized):
                    self._render_movie_detail_page(personalized[p_idx - 1]["id"])
                else:
                    print("❌ Invalid personalized recommendation number.")
            elif choice.isdigit():
                # Select movie from top-rated list
                idx = int(choice)
                top_movies = self.recommender.get_top_rated_movies(15)
                if 1 <= idx <= len(top_movies):
                    selected = top_movies[idx - 1]
                    self._render_movie_detail_page(selected["id"])
                else:
                    print(f"❌ Invalid selection. Please choose between 1 and {len(top_movies)}.")
            else:
                # Direct fuzzy search fallback
                self._handle_search(choice)

    # ==========================================
    # 1. Home Page View
    # ==========================================
    def _render_home_page(self) -> None:
        """Display Home Page with IMDb Top-Rated Discovery and Navigation."""
        top_movies = self.recommender.get_top_rated_movies(15)
        watchlist_count = len(self.memory.get_watchlist())
        watched_count = len(self.memory.get_watched())

        print("\n" + "=" * 80)
        print("                    🎬 MOVIE RECOMMENDATION SYSTEM")
        print("=" * 80)
        print(f"📌 My Watchlist: {watchlist_count} saved | 👁️  Watched: {watched_count} movies")

        # Personalized Shelf
        personalized = self.recommender.get_personalized_home_recommendations(self.memory, top_n=5)
        if personalized:
            print("-" * 80)
            print("✨ RECOMMENDED FOR YOU (Inferred from your Watched & Watchlist):")
            print(f"{'Cmd':<5} {'Title':<30} {'Year':<6} {'Rating':<8} {'Reason'}")
            print("-" * 80)
            for i, p in enumerate(personalized, 1):
                p_title = p["title"][:28] + ".." if len(p["title"]) > 30 else p["title"]
                print(f"p{i:<4} {p_title:<30} {p['release_year']:<6} {p['vote_average']:<8} 💡 {p['reason']}")

        print("-" * 80)
        print("🔥 TOP RATED DISCOVERY (IMDb Weighted Formula):")
        print(f"{'#':<4} {'Title':<34} {'Year':<6} {'Rating':<8} {'Status':<16} {'Genres'}")
        print("-" * 80)

        for i, m in enumerate(top_movies, 1):
            status = self.memory.get_status_display(m["id"])
            title_trunc = m["title"][:32] + ".." if len(m["title"]) > 34 else m["title"]
            genres_trunc = m["genres"][:20] + ".." if len(m["genres"]) > 22 else m["genres"]
            print(f"{i:<4} {title_trunc:<34} {m['release_year']:<6} {m['vote_average']:<8} [{status}] {genres_trunc}")

        print("-" * 80)
        print("Commands:")
        print("  [1-15]         : View details for a Top-Rated movie")
        print("  search <title> : Search for any movie by title (fuzzy match)")
        print("  watchlist      : View your Watchlist")
        print("  watched        : View your Watched movies history")
        print("  profile        : View your personalized taste profile")
        print("  quit / q       : Exit")

    # ==========================================
    # 2. Movie Detail Page & 3-State Tracking
    # ==========================================
    def _render_movie_detail_page(self, movie_id: int) -> None:
        """Dedicated Movie Page with metadata, 3-state controls, and content recommendations."""
        target, recommendations = self.recommender.get_recommendations(movie_id, top_n=10)
        if not target:
            print("❌ Movie not found.")
            return

        # Log page view interaction
        self.memory.log_interaction(action="view_page", movie_id=target["id"], query=target["title"])

        while True:
            curr_status = self.memory.get_status_display(target["id"])
            status_code = self.memory.get_status(target["id"])

            print("\n" + "#" * 80)
            print(f"🎬 {target['title'].upper()} ({target['release_year']})")
            if target.get("tagline"):
                print(f"   \"{target['tagline']}\"")
            print("#" * 80)
            print(f"⭐ Rating      : {target['vote_average']}/10 ({target['vote_count']} votes)")
            print(f"🏷️  Genres      : {target['genres']}")
            print(f"🎬 Director    : {target['director']}")
            print(f"👥 Top Cast    : {target['cast']}")
            print(f"⏱️  Runtime     : {target['runtime']} mins")
            print(f"📌 Current Status: [{curr_status.upper()}]")
            print(f"\n📖 Overview:\n{target['overview']}\n")

            print("-" * 80)
            print(f"🎯 TOP RECOMMENDATIONS FOR '{target['title']}':")
            print("-" * 80)
            for i, rec in enumerate(recommendations, 1):
                rec_status = self.memory.get_status_display(rec["id"])
                print(f"  {i}. {rec['title']} ({rec['release_year']}) - Match: {rec['match_percent']}% [{rec_status}]")

            print("\nAction Menu:")
            print("  [1] Mark as Watched 👁️")
            print("  [2] Add to Watchlist 📌")
            print("  [3] Reset to Default (Unmarked)")
            print("  [r1-r10] View recommended movie (e.g., 'r1')")
            print("  [b] Back to Home")

            act = input("👉 Select action: ").strip().lower()

            if act == "1":
                self.memory.set_status(target["id"], target["title"], "watched", movie_data=target)
                print(f"✅ Marked '{target['title']}' as WATCHED. Your taste profile was updated!")
            elif act == "2":
                self.memory.set_status(target["id"], target["title"], "watchlist", movie_data=target)
                print(f"✅ Added '{target['title']}' to your WATCHLIST.")
            elif act == "3":
                self.memory.set_status(target["id"], target["title"], "default", movie_data=target)
                print(f"✅ Status for '{target['title']}' reset to DEFAULT.")
            elif act.startswith("r") and act[1:].isdigit():
                rec_idx = int(act[1:])
                if 1 <= rec_idx <= len(recommendations):
                    self._render_movie_detail_page(recommendations[rec_idx - 1]["id"])
                    break
                else:
                    print("❌ Invalid recommendation number.")
            elif act in {"b", "back", "h", "home"}:
                break
            else:
                print("❌ Invalid option. Try again.")

    # ==========================================
    # 3. Search Flow
    # ==========================================
    def _handle_search(self, query: str) -> None:
        """Handle fuzzy search matching notebook difflib pipeline."""
        if not query:
            print("⚠️ Please enter a movie title to search.")
            return

        # Log search action
        self.memory.log_interaction(action="search", query=query)

        matches = self.recommender.search_movies(query, limit=15)
        if not matches:
            print(f"❌ No movies found matching '{query}'. Please try another search term.")
            return

        print(f"\n🔍 Search Results for '{query}' ({len(matches)} matches found, limit 15):")
        print(f"{'#':<4} {'Title':<34} {'Year':<6} {'Rating':<8} {'Status':<14} {'Director':<18} {'Genres'}")
        print("-" * 105)

        for i, movie in enumerate(matches, 1):
            status = self.memory.get_status_display(movie["id"])
            title_trunc = movie["title"][:32] + ".." if len(movie["title"]) > 34 else movie["title"]
            director_trunc = movie["director"][:16] + ".." if len(movie["director"]) > 18 else movie["director"]
            genres_trunc = movie["genres"][:20] + ".." if len(movie["genres"]) > 22 else movie["genres"]
            print(f"{i:<4} {title_trunc:<34} {movie['release_year']:<6} {movie['vote_average']:<8} [{status:<10}] {director_trunc:<18} {genres_trunc}")

        print("-" * 105)
        sel = input(f"👉 Select movie number (1-{len(matches)}) to view details (or 'b' to back): ").strip()
        if sel.isdigit() and 1 <= int(sel) <= len(matches):
            chosen = matches[int(sel) - 1]
            self._render_movie_detail_page(chosen["id"])

    # ==========================================
    # 4. Watchlist & Watched Views
    # ==========================================
    def _render_watchlist_page(self) -> None:
        """Display movies on user's Watchlist."""
        watchlist = self.memory.get_watchlist()
        print("\n" + "=" * 80)
        print("📌 MY WATCHLIST")
        print("=" * 80)
        if not watchlist:
            print("Your watchlist is currently empty. Add movies using option [2] on any movie page!")
            input("\nPress Enter to return...")
            return

        for i, item in enumerate(watchlist, 1):
            movie = self.recommender.get_movie_by_id(item["movie_id"])
            yr = movie["release_year"] if movie else ""
            genres = movie["genres"] if movie else ""
            print(f"{i:<3} {item['title']} ({yr}) - {genres}")

        print("-" * 80)
        choice = input("👉 Select movie # to open (or 'b' to back): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(watchlist):
            movie_id = watchlist[int(choice) - 1]["movie_id"]
            self._render_movie_detail_page(movie_id)

    def _render_watched_page(self) -> None:
        """Display movies marked as Watched."""
        watched = self.memory.get_watched()
        print("\n" + "=" * 80)
        print("👁️ WATCHED MOVIES")
        print("=" * 80)
        if not watched:
            print("You haven't marked any movies as watched yet.")
            input("\nPress Enter to return...")
            return

        for i, item in enumerate(watched, 1):
            movie = self.recommender.get_movie_by_id(item["movie_id"])
            rating = f"{movie['vote_average']}/10" if movie else ""
            print(f"{i:<3} {item['title']} (Rating: {rating}) - Marked: {item['updated_at'][:10]}")

        print("-" * 80)
        choice = input("👉 Select movie # to open (or 'b' to back): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(watched):
            movie_id = watched[int(choice) - 1]["movie_id"]
            self._render_movie_detail_page(movie_id)

    def _render_profile_page(self) -> None:
        """Display user taste profile affinities."""
        profile = self.memory.get_user_profile()
        genres = sorted(profile.get("favorite_genres", {}).items(), key=lambda x: x[1], reverse=True)[:5]
        directors = sorted(profile.get("favorite_directors", {}).items(), key=lambda x: x[1], reverse=True)[:5]
        actors = sorted(profile.get("favorite_actors", {}).items(), key=lambda x: x[1], reverse=True)[:5]

        print("\n" + "=" * 80)
        print("🧬 PERSONALIZED TASTE PROFILE")
        print("=" * 80)
        print("Based on your Watched & Watchlist interactions:")
        print("\n🎭 Top Favorite Genres:")
        if genres:
            for g, score in genres:
                print(f"  • {g} (affinity weight: {score})")
        else:
            print("  (None recorded yet - mark some movies as watched!)")

        print("\n🎬 Top Favorite Directors:")
        if directors:
            for d, score in directors:
                print(f"  • {d} (affinity weight: {score})")
        else:
            print("  (None recorded yet)")

        print("\n🌟 Top Favorite Actors:")
        if actors:
            for a, score in actors:
                print(f"  • {a} (affinity weight: {score})")
        else:
            print("  (None recorded yet)")

        input("\nPress Enter to return...")


def main():
    app = MovieAppCLI()
    app.run()


if __name__ == "__main__":
    main()
