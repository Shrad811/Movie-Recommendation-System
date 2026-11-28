"""Streamlit Web Application for CineMatch Movie Recommendation System."""

import html
import os
import sys
from typing import Any, Dict, List, Optional
import streamlit as st
import streamlit.components.v1 as components

# Ensure project root is on Python path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.memory_manager import MemoryManager
from src.metadata_parser import extract_actors, extract_genres
from src.poster_service import get_poster_url, is_api_key_configured, prefetch_posters
from src.recommender import MovieRecommender

CSV_PATH = os.path.join(PROJECT_ROOT, "data", "movies.csv")

st.set_page_config(
    page_title="CineMatch — Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def escape_html(value: Any) -> str:
    """Escape text safely for inclusion inside HTML elements and attributes."""
    return html.escape(str(value or ""), quote=True)


def inject_custom_css() -> None:
    """Inject accessible, high-contrast CSS for cards, badges, and focus states."""
    st.markdown(
        """
        <style>
            .main-title {
                font-size: 2.15rem;
                font-weight: 700;
                line-height: 1.2;
                margin-bottom: 0.2rem;
            }
            .sub-title {
                color: #cbd5e1;
                font-size: 1.0rem;
                line-height: 1.45;
                margin-bottom: 1.15rem;
            }
            .movie-title-clamp {
                display: -webkit-box;
                -webkit-line-clamp: 2;
                -webkit-box-orient: vertical;
                overflow: hidden;
                text-overflow: ellipsis;
                min-height: 2.8em;
                line-height: 1.4em;
                font-weight: 600;
                font-size: 0.96rem;
                margin-top: 0.35rem;
                margin-bottom: 0.25rem;
            }
            .badge-status-watched {
                background-color: #064e3b;
                color: #6ee7b7;
                border: 1px solid #059669;
                padding: 2px 8px;
                border-radius: 6px;
                font-size: 0.76rem;
                font-weight: 600;
                display: inline-block;
            }
            .badge-status-watchlist {
                background-color: #78350f;
                color: #fde68a;
                border: 1px solid #d97706;
                padding: 2px 8px;
                border-radius: 6px;
                font-size: 0.76rem;
                font-weight: 600;
                display: inline-block;
            }
            .badge-status-default {
                background-color: #1e293b;
                color: #cbd5e1;
                border: 1px solid #475569;
                padding: 2px 8px;
                border-radius: 6px;
                font-size: 0.76rem;
                display: inline-block;
            }
            .badge-reason {
                background-color: rgba(37, 99, 235, 0.18);
                color: #bfdbfe;
                border: 1px solid rgba(96, 165, 250, 0.45);
                padding: 3px 8px;
                border-radius: 6px;
                font-size: 0.75rem;
                font-weight: 500;
                display: -webkit-box;
                -webkit-line-clamp: 1;
                -webkit-box-orient: vertical;
                overflow: hidden;
                text-overflow: ellipsis;
                margin-top: 4px;
                margin-bottom: 4px;
            }
            button:focus-visible,
            input:focus-visible,
            select:focus-visible {
                outline: 2px solid #60a5fa !important;
                outline-offset: 2px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading CineMatch ML engine...")
def get_recommender(csv_mtime: float) -> MovieRecommender:
    """Cache ``MovieRecommender`` keyed by ``movies.csv`` modification timestamp."""
    del csv_mtime  # Used solely as cache-busting key
    return MovieRecommender(csv_path=CSV_PATH)


def get_memory_manager() -> MemoryManager:
    """Retrieve or initialize session-scoped ``MemoryManager``."""
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = MemoryManager()
    return st.session_state.memory_manager


def init_session_state() -> None:
    """Initialize required Streamlit session state keys cleanly."""
    defaults: Dict[str, Any] = {
        "selected_movie_id": None,
        "current_nav": "home",
        "nav_history": [],
        "search_query": "",
        "search_results": [],
        "scroll_to_top": False,
        "confirm_reset_memory": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def navigate_to(nav_name: str, movie_id: Optional[int] = None) -> None:
    """Push current view onto navigation stack and switch to the target view."""
    current_entry = {
        "nav": st.session_state.current_nav,
        "movie_id": st.session_state.selected_movie_id,
    }
    if not st.session_state.nav_history or st.session_state.nav_history[-1] != current_entry:
        st.session_state.nav_history.append(current_entry)
    if len(st.session_state.nav_history) > 30:
        st.session_state.nav_history = st.session_state.nav_history[-30:]

    st.session_state.current_nav = nav_name
    if movie_id is not None:
        st.session_state.selected_movie_id = movie_id
    st.session_state.scroll_to_top = True


def navigate_back() -> None:
    """Pop previous view from navigation stack and restore it."""
    if st.session_state.nav_history:
        prev = st.session_state.nav_history.pop()
        st.session_state.current_nav = prev.get("nav", "home")
        st.session_state.selected_movie_id = prev.get("movie_id")
    else:
        st.session_state.current_nav = "home"
    st.session_state.scroll_to_top = True


def perform_search(query: str, recommender: MovieRecommender, memory: MemoryManager) -> None:
    """Execute multi-match search and navigate to Search Results view."""
    clean_query = query.strip()
    if clean_query:
        memory.log_interaction("search", query=clean_query)
        results = recommender.search_movies(clean_query, limit=15)
        st.session_state.search_query = clean_query
        st.session_state.search_results = results
        navigate_to("search_results")


def render_status_badge(status: str, label: str) -> str:
    """Return an HTML status pill with accessible contrast."""
    cls = (
        "badge-status-watched"
        if status == "watched"
        else ("badge-status-watchlist" if status == "watchlist" else "badge-status-default")
    )
    return f"<span class='{cls}' role='status'>{escape_html(label)}</span>"


def _set_movie_status(
    memory: MemoryManager,
    movie: Dict[str, Any],
    new_status: str,
) -> None:
    """Update movie status and surface a non-intrusive toast confirmation."""
    memory.set_status(movie["id"], movie["title"], new_status, movie_data=movie)
    labels = {
        "watched": f"Marked '{movie['title']}' as Watched",
        "watchlist": f"Added '{movie['title']}' to Watchlist",
        "default": f"Reset '{movie['title']}' to Default",
    }
    st.toast(labels.get(new_status, "Status updated"))


def render_movie_card(
    movie: Dict[str, Any],
    memory: MemoryManager,
    key_prefix: str,
    show_reason: bool = False,
    show_match: bool = False,
    show_quick_actions: bool = False,
    show_seen_date: bool = False,
    show_remove: bool = False,
    primary_detail_button: bool = False,
) -> None:
    """Render a consistent, accessible movie card inside a grid column."""
    mid = movie["id"]
    title = movie["title"]
    year = movie["release_year"]
    safe_title = escape_html(title)

    st.image(get_poster_url(mid, title), use_container_width=True)
    status = memory.get_status(mid)
    status_label = memory.get_status_display(mid)

    if show_reason and movie.get("reason"):
        safe_reason = escape_html(movie["reason"])
        st.markdown(
            f"<div class='badge-reason' title='{safe_reason}'>💡 {safe_reason}</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"<div class='movie-title-clamp' title='{safe_title} ({escape_html(year)})'>{safe_title} ({escape_html(year)})</div>",
        unsafe_allow_html=True,
    )
    st.markdown(render_status_badge(status, status_label), unsafe_allow_html=True)

    meta_parts = [f"⭐ **{movie['vote_average']}/10**"]
    if show_match and movie.get("match_percent") is not None:
        meta_parts.append(f"Match: **{movie['match_percent']}%**")
    elif show_seen_date and movie.get("_updated_at"):
        meta_parts.append(f"Seen: {movie['_updated_at'][:10]}")
    elif movie.get("genres"):
        meta_parts.append(movie["genres"][:28])
    st.caption(" · ".join(meta_parts))

    if st.button(
        "View Details",
        key=f"{key_prefix}_view_{mid}",
        type="primary" if primary_detail_button else "secondary",
        help=f"Open full details and similar movies for {title}",
        use_container_width=True,
    ):
        navigate_to("movie_detail", movie_id=mid)
        st.rerun()

    if show_quick_actions:
        b1, b2 = st.columns(2)
        with b1:
            if status != "watchlist":
                if st.button(
                    "📌 Save",
                    key=f"{key_prefix}_wl_{mid}",
                    help=f"Add {title} to your Watchlist",
                    use_container_width=True,
                ):
                    _set_movie_status(memory, movie, "watchlist")
                    st.rerun()
        with b2:
            if status != "watched":
                if st.button(
                    "👁️ Seen",
                    key=f"{key_prefix}_wd_{mid}",
                    help=f"Mark {title} as Watched",
                    use_container_width=True,
                ):
                    _set_movie_status(memory, movie, "watched")
                    st.rerun()
    elif show_remove:
        if st.button(
            "🗑️ Remove",
            key=f"{key_prefix}_rm_{mid}",
            help=f"Remove {title} from Watchlist",
            use_container_width=True,
        ):
            _set_movie_status(memory, movie, "default")
            st.rerun()


def render_movie_grid(
    movies: List[Dict[str, Any]],
    memory: MemoryManager,
    key_prefix: str,
    num_cols: int = 5,
    **card_kwargs: Any,
) -> None:
    """Render a responsive multi-column grid of movie cards."""
    if not movies:
        return
    prefetch_posters(movies)
    for row_start in range(0, len(movies), num_cols):
        row_items = movies[row_start : row_start + num_cols]
        cols = st.columns(num_cols)
        for j, movie in enumerate(row_items):
            with cols[j]:
                render_movie_card(
                    movie=movie,
                    memory=memory,
                    key_prefix=f"{key_prefix}_{row_start + j}",
                    **card_kwargs,
                )


def render_sidebar(
    recommender: MovieRecommender,
    memory: MemoryManager,
    watchlist_items: List[Dict[str, Any]],
    watched_items: List[Dict[str, Any]],
) -> None:
    """Render sidebar with branding, TMDB API status, navigation, and quick lookup."""
    with st.sidebar:
        st.title("🎬 CineMatch")
        st.caption(f"Catalog: **{len(recommender.df):,}** movies")

        if is_api_key_configured():
            st.success("🟢 **TMDB Posters Connected**")
        else:
            with st.expander("ℹ️ Enable Live TMDB Posters"):
                st.markdown(
                    "Real movie posters are fetched via the **TMDB API**.\n\n"
                    "**Setup Instructions:**\n"
                    "1. Get a free API key at [themoviedb.org](https://www.themoviedb.org/settings/api).\n"
                    "2. Add your key to `.env` or `.streamlit/secrets.toml`:\n"
                    "   ```toml\n"
                    "   TMDB_API_KEY = \"your_api_key_here\"\n"
                    "   ```\n"
                    "*Currently displaying accessible dark-themed placeholder posters.*"
                )

        st.divider()
        st.markdown("### 🧭 Quick Navigation")
        nav_items = [
            ("home", "🏠 Home"),
            ("watchlist", f"📌 Watchlist ({len(watchlist_items)})"),
            ("watched", f"👁️ Watched ({len(watched_items)})"),
            ("profile", "🧬 Taste Profile"),
        ]
        for nav_key, nav_label in nav_items:
            if st.button(
                nav_label,
                key=f"sidebar_nav_{nav_key}",
                type="primary" if st.session_state.current_nav == nav_key else "secondary",
                use_container_width=True,
            ):
                navigate_to(nav_key)
                st.rerun()

        st.divider()
        with st.form(key="sidebar_search_form"):
            side_q = st.text_input("🔍 Quick Search", placeholder="e.g. Avatar, Batman...", value="")
            if st.form_submit_button("Search Catalog", use_container_width=True) and side_q.strip():
                perform_search(side_q, recommender, memory)
                st.rerun()

        st.divider()
        st.markdown("### 🎯 Jump to Title")
        all_titles = sorted(set(recommender.movie_name_list))
        quick_choice = st.selectbox(
            "Direct Title Lookup",
            ["-- Select a Title --"] + all_titles,
            index=0,
            key="sidebar_title_lookup",
        )
        if quick_choice != "-- Select a Title --":
            movie = recommender.get_movie_by_title(quick_choice)
            if movie:
                navigate_to("movie_detail", movie_id=movie["id"])
                st.rerun()


def render_top_nav(
    recommender: MovieRecommender,
    memory: MemoryManager,
    watchlist_items: List[Dict[str, Any]],
    watched_items: List[Dict[str, Any]],
) -> None:
    """Render persistent top navigation bar and search bar."""
    nav_c1, nav_c2, nav_c3, nav_c4, nav_search = st.columns([1.1, 1.35, 1.35, 1.2, 3.0])
    buttons = [
        (nav_c1, "home", "🏠 Home", "top_nav_home"),
        (nav_c2, "watchlist", f"📌 Watchlist ({len(watchlist_items)})", "top_nav_watchlist"),
        (nav_c3, "watched", f"👁️ Watched ({len(watched_items)})", "top_nav_watched"),
        (nav_c4, "profile", "🧬 Profile", "top_nav_profile"),
    ]
    for col, nav_key, label, btn_key in buttons:
        with col:
            if st.button(
                label,
                key=btn_key,
                type="primary" if st.session_state.current_nav == nav_key else "secondary",
                use_container_width=True,
            ):
                navigate_to(nav_key)
                st.rerun()

    with nav_search:
        with st.form(key="top_search_form", border=False):
            s_col1, s_col2 = st.columns([4, 1.2])
            with s_col1:
                top_q = st.text_input(
                    "Search movies",
                    placeholder="Search movies by title (e.g. Inception, Spirited Away)...",
                    label_visibility="collapsed",
                    key="top_search_input",
                )
            with s_col2:
                if st.form_submit_button("🔍 Search", use_container_width=True) and top_q.strip():
                    perform_search(top_q, recommender, memory)
                    st.rerun()

    st.divider()


def render_home_view(
    recommender: MovieRecommender,
    memory: MemoryManager,
    watchlist_items: List[Dict[str, Any]],
    watched_items: List[Dict[str, Any]],
) -> None:
    """Render Home View with Personalized Shelf, Watchlist Shelf, and Top-Rated Discovery."""
    st.markdown("<div class='main-title'>🎬 Welcome to CineMatch</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Discover top-rated classics and personalized recommendations powered by NLP content filtering.</div>",
        unsafe_allow_html=True,
    )

    total_interacted = len(watched_items) + len(watchlist_items)

    if total_interacted == 0:
        st.info(
            "💡 **Unlock Personalized Recommendations:** Add movies to your **Watched** list or **Watchlist** "
            "using Search or Top-Rated Discovery below to teach CineMatch your taste profile."
        )
    else:
        st.markdown("### ✨ Recommended For You")
        st.caption("Personalized picks inferred from your Watched (1.0) and Watchlist (0.6) history + metadata taste profile.")

        personalized_recs = recommender.get_personalized_home_recommendations(memory, top_n=15)
        if personalized_recs:
            render_movie_grid(
                personalized_recs,
                memory,
                key_prefix="home_rec",
                num_cols=5,
                show_reason=True,
                show_match=True,
                show_quick_actions=True,
                primary_detail_button=True,
            )
            st.divider()

        if watchlist_items:
            st.markdown("### 📌 From Your Watchlist")
            st.caption("Quick picks saved to watch later.")
            quick_movies = [m for item in watchlist_items[:5] if (m := recommender.get_movie_by_id(item["movie_id"]))]
            if quick_movies:
                render_movie_grid(
                    quick_movies,
                    memory,
                    key_prefix="home_wl",
                    num_cols=min(len(quick_movies), 5),
                    show_quick_actions=True,
                )
                st.divider()

    col_h1, col_h2, col_h3 = st.columns([2.6, 1.4, 1.2])
    with col_h1:
        st.subheader("🔥 Top-Rated Discovery (IMDb Weighted Formula)")
        st.caption("Filtered using IMDb's weighted rating formula with an 80th-percentile vote threshold.")
    with col_h2:
        genres = ["All Genres"] + recommender.get_all_genres()
        selected_genre = st.selectbox("Filter by Genre", genres, key="home_genre_filter")
    with col_h3:
        top_count = st.slider("Movies to show", min_value=5, max_value=25, value=15, step=5, key="home_top_slider")

    if selected_genre == "All Genres":
        top_movies = recommender.get_top_rated_movies(top_n=top_count)
    else:
        pool = recommender.get_top_rated_movies(top_n=250)
        top_movies = [
            m for m in pool if selected_genre in extract_genres(m.get("genres", ""))
        ][:top_count]

    if not top_movies:
        st.info(f"No top-rated movies found for genre '{selected_genre}'.")
    else:
        render_movie_grid(top_movies, memory, key_prefix="home_top", num_cols=5)


def render_search_results_view(recommender: MovieRecommender, memory: MemoryManager) -> None:
    """Render Search Results with client-side sorting, watched filter, and 2-column detail cards."""
    query = st.session_state.search_query
    raw_results = st.session_state.search_results

    col_hdr1, col_hdr2 = st.columns([4, 1])
    with col_hdr1:
        st.markdown(
            f"<div class='main-title'>🔍 Search Results for '{escape_html(query)}'</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='sub-title'>Found <b>{len(raw_results)}</b> matching movie(s).</div>",
            unsafe_allow_html=True,
        )
    with col_hdr2:
        if st.button("⬅️ Back", key="search_back_btn", use_container_width=True):
            navigate_back()
            st.rerun()

    if not raw_results:
        st.warning(f"No movies found matching '{query}'. Try a different title or keyword.")
        if st.button("Return to Home", key="search_empty_home"):
            navigate_to("home")
            st.rerun()
        return

    f_col1, f_col2, f_col3, _ = st.columns([1.4, 1.4, 1.4, 2.2])
    with f_col1:
        sort_mode = st.selectbox("Sort by", ["Best Match", "Highest Rated", "Newest"], key="search_sort_mode")
    with f_col2:
        filter_mode = st.selectbox("Status Filter", ["All", "Hide Watched"], key="search_filter_mode")
    with f_col3:
        result_genres = sorted({g for m in raw_results for g in extract_genres(m.get("genres", ""))})
        genre_filter = st.selectbox("Genre Filter", ["All Genres"] + result_genres, key="search_genre_filter")

    display_results = list(raw_results)
    if filter_mode == "Hide Watched":
        display_results = [m for m in display_results if memory.get_status(m["id"]) != "watched"]
    if genre_filter != "All Genres":
        display_results = [m for m in display_results if genre_filter in extract_genres(m.get("genres", ""))]

    if sort_mode == "Highest Rated":
        display_results.sort(key=lambda m: float(m.get("vote_average", 0.0)), reverse=True)
    elif sort_mode == "Newest":
        display_results.sort(key=lambda m: str(m.get("release_date", "")), reverse=True)

    if not display_results:
        st.info("No matching results remain with your active filters.")
        return

    prefetch_posters(display_results)
    for row_start in range(0, len(display_results), 2):
        cols = st.columns(2)
        for j, movie in enumerate(display_results[row_start : row_start + 2]):
            mid = movie["id"]
            with cols[j]:
                with st.container(border=True):
                    c_p, c_i = st.columns([1, 2.8])
                    with c_p:
                        st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                    with c_i:
                        status = memory.get_status(mid)
                        status_label = memory.get_status_display(mid)
                        st.markdown(f"**{row_start + j + 1}. {movie['title']} ({movie['release_year']})**")
                        st.markdown(render_status_badge(status, status_label), unsafe_allow_html=True)
                        st.caption(f"⭐ **{movie['vote_average']}/10** ({movie['vote_count']:,}) · 🎬 {movie['director']}")
                        st.caption(f"🏷️ {movie['genres'] or 'Genres N/A'}")
                        st.write(movie.get("overview_snippet", ""))
                        if st.button(
                            "View Details",
                            key=f"search_view_{mid}_{row_start + j}",
                            type="primary",
                            help=f"Open movie page for {movie['title']}",
                        ):
                            navigate_to("movie_detail", movie_id=mid)
                            st.rerun()


def render_movie_detail_view(recommender: MovieRecommender, memory: MemoryManager) -> None:
    """Render dedicated Movie Detail View with 3-state tracking and similar recommendations."""
    target, recommendations = recommender.get_recommendations(st.session_state.selected_movie_id, top_n=10)

    if not target:
        st.error("Movie not found.")
        if st.button("Return to Home", key="detail_missing_home"):
            navigate_to("home")
            st.rerun()
        return

    memory.log_interaction("view_page", movie_id=target["id"], query=target["title"])
    prefetch_posters([target] + recommendations)

    col_b1, col_b2, _ = st.columns([1.2, 1.2, 4])
    with col_b1:
        if st.button("⬅️ Back", key="detail_back_btn", use_container_width=True):
            navigate_back()
            st.rerun()
    with col_b2:
        if st.button("🏠 Home", key="detail_home_btn", use_container_width=True):
            navigate_to("home")
            st.rerun()

    st.divider()

    col_poster, col_info = st.columns([1, 2.5])
    with col_poster:
        st.image(get_poster_url(target["id"], target["title"]), use_container_width=True)

    with col_info:
        st.markdown(f"## {target['title']} ({target['release_year']})")
        if target.get("tagline"):
            st.markdown(f"*\"{target['tagline']}\"*")

        parsed_genres = ", ".join(extract_genres(target["genres"])) or "N/A"
        parsed_cast = ", ".join(extract_actors(target["cast"], max_actors=5)) or "N/A"
        st.markdown(f"⭐ **Rating:** {target['vote_average']} / 10 ({target['vote_count']:,} votes)")
        st.markdown(f"🏷️ **Genres:** `{parsed_genres}`")
        st.markdown(f"🎬 **Director:** **{target['director']}**")
        st.markdown(f"👥 **Cast:** {parsed_cast}")
        st.markdown(f"⏱️ **Runtime:** {target.get('runtime_display', 'Runtime N/A')}")

        st.markdown("### 📌 Tracking Status")
        curr_status = memory.get_status(target["id"])
        curr_label = memory.get_status_display(target["id"])

        btn_c1, btn_c2, btn_c3 = st.columns(3)
        with btn_c1:
            if st.button(
                "✅ Watched" if curr_status == "watched" else "👁️ Mark Watched",
                key=f"detail_wd_{target['id']}",
                type="primary" if curr_status == "watched" else "secondary",
                use_container_width=True,
            ):
                _set_movie_status(memory, target, "watched")
                st.rerun()
        with btn_c2:
            if st.button(
                "✅ On Watchlist" if curr_status == "watchlist" else "📌 Add Watchlist",
                key=f"detail_wl_{target['id']}",
                type="primary" if curr_status == "watchlist" else "secondary",
                use_container_width=True,
            ):
                _set_movie_status(memory, target, "watchlist")
                st.rerun()
        with btn_c3:
            if st.button(
                "🔄 Reset Status",
                key=f"detail_def_{target['id']}",
                disabled=(curr_status == "default"),
                use_container_width=True,
            ):
                _set_movie_status(memory, target, "default")
                st.rerun()

        st.markdown(f"**Current State:** {render_status_badge(curr_status, curr_label)}", unsafe_allow_html=True)

    st.markdown("### 📖 Overview")
    st.write(target["overview"])

    st.divider()
    st.markdown(f"### 🎯 Similar Movies to '{target['title']}'")
    st.caption("Computed in real time via sparse TF-IDF & Cosine Similarity.")

    render_movie_grid(
        recommendations,
        memory,
        key_prefix="detail_sim",
        num_cols=5,
        show_match=True,
    )


def render_watchlist_view(
    recommender: MovieRecommender,
    memory: MemoryManager,
    watchlist_items: List[Dict[str, Any]],
) -> None:
    """Render saved Watchlist movies with quick actions."""
    st.markdown("<div class='main-title'>📌 My Watchlist</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Movies you've saved to watch later.</div>", unsafe_allow_html=True)

    if not watchlist_items:
        st.info("Your Watchlist is empty. Browse movies from Home or Search to add titles.")
        return

    wl_movies = [m for item in watchlist_items if (m := recommender.get_movie_by_id(item["movie_id"]))]
    st.write(f"You have **{len(wl_movies)}** movie(s) saved:")
    render_movie_grid(
        wl_movies,
        memory,
        key_prefix="wl",
        num_cols=5,
        show_remove=True,
    )


def render_watched_view(
    recommender: MovieRecommender,
    memory: MemoryManager,
    watched_items: List[Dict[str, Any]],
) -> None:
    """Render Watched history view."""
    st.markdown("<div class='main-title'>👁️ Watched Movies</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Movies you have already seen. These shape your personalized recommendations.</div>",
        unsafe_allow_html=True,
    )

    if not watched_items:
        st.info("No watched movies logged yet. Mark movies as Watched to build your recommendation profile.")
        return

    wd_movies: List[Dict[str, Any]] = []
    for item in watched_items:
        m = recommender.get_movie_by_id(item["movie_id"])
        if m:
            m_copy = dict(m)
            m_copy["_updated_at"] = item.get("updated_at", "")
            wd_movies.append(m_copy)

    st.write(f"You have watched **{len(wd_movies)}** movie(s):")
    render_movie_grid(
        wd_movies,
        memory,
        key_prefix="wd",
        num_cols=5,
        show_seen_date=True,
    )


def render_profile_view(
    memory: MemoryManager,
    watchlist_items: List[Dict[str, Any]],
    watched_items: List[Dict[str, Any]],
) -> None:
    """Render user taste profile progress bars, activity log, and two-step memory reset."""
    st.markdown("<div class='main-title'>🧬 Personalized Taste Profile</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Inferred from your Watched history and Watchlist selections.</div>", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("👁️ Movies Watched", len(watched_items))
    m2.metric("📌 Watchlist Size", len(watchlist_items))
    m3.metric("📜 Logged Events", len(memory.data.get("interaction_history", [])))

    st.divider()

    profile = memory.get_user_profile()
    fav_genres = sorted(profile.get("favorite_genres", {}).items(), key=lambda x: x[1], reverse=True)[:8]
    fav_directors = sorted(profile.get("favorite_directors", {}).items(), key=lambda x: x[1], reverse=True)[:8]
    fav_actors = sorted(profile.get("favorite_actors", {}).items(), key=lambda x: x[1], reverse=True)[:8]

    col1, col2, col3 = st.columns(3)
    sections = [
        (col1, "🎭 Top Genres", fav_genres, "Mark movies as watched to learn your favorite genres."),
        (col2, "🎬 Top Directors", fav_directors, "Mark movies as watched to learn your favorite directors."),
        (col3, "🌟 Top Actors", fav_actors, "Mark movies as watched to learn your favorite actors."),
    ]
    for col, heading, items, empty_msg in sections:
        with col:
            st.subheader(heading)
            if items:
                max_weight = items[0][1] or 1
                for label, weight in items:
                    st.write(f"**{label}** ({weight})")
                    st.progress(min(1.0, weight / max_weight))
            else:
                st.info(empty_msg)

    st.divider()
    st.markdown("### 📜 Recent Activity History")
    recent_interactions = memory.get_interaction_history(limit=12)
    if recent_interactions:
        for event in recent_interactions:
            action = str(event.get("action", "activity")).upper()
            title = event.get("query") or f"Movie ID {event.get('movie_id')}"
            ts = str(event.get("timestamp", ""))[:19].replace("T", " ")
            st.text(f"[{ts}] {action}: {title}")
    else:
        st.caption("No interaction logs recorded yet.")

    st.divider()
    st.markdown("### ⚠️ Manage User Memory")
    if not st.session_state.confirm_reset_memory:
        if st.button("🗑️ Reset User Memory", key="btn_reset_memory_step1", type="secondary"):
            st.session_state.confirm_reset_memory = True
            st.rerun()
    else:
        st.warning("Are you sure? This clears all Watched movies, Watchlist items, learned taste affinities, and activity logs.")
        r_c1, r_c2, _ = st.columns([1.5, 1.5, 4])
        with r_c1:
            if st.button("⚠️ Yes, Clear Everything", key="btn_reset_memory_confirm", type="primary", use_container_width=True):
                memory.reset_memory()
                st.session_state.confirm_reset_memory = False
                st.toast("User memory has been reset.")
                st.rerun()
        with r_c2:
            if st.button("Cancel", key="btn_reset_memory_cancel", use_container_width=True):
                st.session_state.confirm_reset_memory = False
                st.rerun()


def main() -> None:
    """Application entrypoint rendering layout and dispatching active view."""
    inject_custom_css()
    init_session_state()

    csv_mtime = os.path.getmtime(CSV_PATH) if os.path.exists(CSV_PATH) else 0.0
    recommender = get_recommender(csv_mtime)
    memory = get_memory_manager()

    if memory.needs_profile_migration():
        memory.rebuild_profile_from_df(recommender.df)

    if st.session_state.scroll_to_top:
        components.html(
            "<script>const main = window.parent.document.querySelector('section.main'); if (main) main.scrollTo({top: 0, behavior: 'instant'});</script>",
            height=0,
        )
        st.session_state.scroll_to_top = False

    watchlist_items = memory.get_watchlist()
    watched_items = memory.get_watched()

    render_sidebar(recommender, memory, watchlist_items, watched_items)
    render_top_nav(recommender, memory, watchlist_items, watched_items)

    nav = st.session_state.current_nav
    if nav == "home":
        render_home_view(recommender, memory, watchlist_items, watched_items)
    elif nav == "search_results":
        render_search_results_view(recommender, memory)
    elif nav == "movie_detail" and st.session_state.selected_movie_id is not None:
        render_movie_detail_view(recommender, memory)
    elif nav == "watchlist":
        render_watchlist_view(recommender, memory, watchlist_items)
    elif nav == "watched":
        render_watched_view(recommender, memory, watched_items)
    elif nav == "profile":
        render_profile_view(memory, watchlist_items, watched_items)
    else:
        render_home_view(recommender, memory, watchlist_items, watched_items)


if __name__ == "__main__":
    main()
