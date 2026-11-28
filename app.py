"""Streamlit Web Application for CineMatch Movie Recommendation System."""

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
    page_title="CineMatch - Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for uniform card alignment, 2-line title clamping, and status badges
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1.0rem;
        margin-bottom: 1.2rem;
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
        margin-bottom: 0.2rem;
    }
    .badge-status-watched {
        background-color: #065f46;
        color: #34d399;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-status-watchlist {
        background-color: #78350f;
        color: #fbbf24;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-status-default {
        background-color: #334155;
        color: #94a3b8;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.76rem;
        display: inline-block;
    }
    .badge-reason {
        background-color: rgba(59, 130, 246, 0.12);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.35);
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.74rem;
        font-weight: 500;
        display: -webkit-box;
        -webkit-line-clamp: 1;
        -webkit-box-orient: vertical;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-top: 4px;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading CineMatch ML engine...")
def get_recommender(csv_mtime: float) -> MovieRecommender:
    """Cache MovieRecommender keyed by movies.csv modification timestamp."""
    return MovieRecommender(csv_path=CSV_PATH)


def get_memory_manager() -> MemoryManager:
    """Retrieve or initialize session-scoped MemoryManager."""
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = MemoryManager()
    return st.session_state.memory_manager


csv_mtime = os.path.getmtime(CSV_PATH) if os.path.exists(CSV_PATH) else 0.0
recommender = get_recommender(csv_mtime)
memory = get_memory_manager()
if memory.needs_profile_migration():
    memory.rebuild_profile_from_df(recommender.df)

# Initialize Session State & Navigation History Stack
if "selected_movie_id" not in st.session_state:
    st.session_state.selected_movie_id = None
if "current_nav" not in st.session_state:
    st.session_state.current_nav = "home"
if "nav_history" not in st.session_state:
    st.session_state.nav_history = []
if "search_query" not in st.session_state:
    st.session_state.search_query = ""
if "search_results" not in st.session_state:
    st.session_state.search_results = []
if "scroll_to_top" not in st.session_state:
    st.session_state.scroll_to_top = False
if "confirm_reset_memory" not in st.session_state:
    st.session_state.confirm_reset_memory = False


def navigate_to(nav_name: str, movie_id: Optional[int] = None) -> None:
    """Push current view onto navigation stack and switch to target view."""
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


def perform_search(query: str) -> None:
    """Execute search returning up to 15 matches and transition to Search Results View."""
    clean_query = query.strip()
    if clean_query:
        memory.log_interaction("search", query=clean_query)
        results = recommender.search_movies(clean_query, limit=15)
        st.session_state.search_query = clean_query
        st.session_state.search_results = results
        navigate_to("search_results")


def render_status_badge(status: str, label: str) -> str:
    """Return HTML span for movie status badge."""
    cls = (
        "badge-status-watched"
        if status == "watched"
        else ("badge-status-watchlist" if status == "watchlist" else "badge-status-default")
    )
    return f"<span class='{cls}'>{label}</span>"


# Scroll-to-top helper on view transitions
if st.session_state.scroll_to_top:
    components.html(
        "<script>window.parent.document.querySelector('section.main').scrollTo({top: 0, behavior: 'instant'});</script>",
        height=0,
    )
    st.session_state.scroll_to_top = False


# ==============================================================================
# SIDEBAR: BRANDING, TMDB STATUS & DIRECT TITLE LOOKUP
# ==============================================================================
watchlist_items = memory.get_watchlist()
watched_items = memory.get_watched()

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
                "   ```bash\n"
                "   TMDB_API_KEY=\"your_api_key_here\"\n"
                "   ```\n"
                "*Currently displaying dark-themed placeholder posters.*"
            )

    st.divider()
    with st.form(key="sidebar_search_form"):
        side_q = st.text_input("🔍 Quick Search:", placeholder="e.g. Avatar, Batman...", value="")
        if st.form_submit_button("Search", use_container_width=True) and side_q.strip():
            perform_search(side_q)
            st.rerun()

    st.divider()
    st.markdown("### 🎯 Jump to Title")
    all_titles = sorted(set(recommender.movie_name_list))
    quick_choice = st.selectbox("Direct Title Lookup:", ["-- Select a Title --"] + all_titles, index=0, key="sidebar_title_lookup")
    if quick_choice != "-- Select a Title --":
        movie = recommender.get_movie_by_title(quick_choice)
        if movie:
            navigate_to("movie_detail", movie_id=movie["id"])
            st.rerun()


# ==============================================================================
# PERSISTENT TOP NAVIGATION & SEARCH BAR
# ==============================================================================
nav_c1, nav_c2, nav_c3, nav_c4, nav_search = st.columns([1.1, 1.3, 1.3, 1.3, 3.0])
with nav_c1:
    if st.button(
        "🏠 Home",
        key="top_nav_home",
        type="primary" if st.session_state.current_nav == "home" else "secondary",
        use_container_width=True,
    ):
        navigate_to("home")
        st.rerun()
with nav_c2:
    if st.button(
        f"📌 Watchlist ({len(watchlist_items)})",
        key="top_nav_watchlist",
        type="primary" if st.session_state.current_nav == "watchlist" else "secondary",
        use_container_width=True,
    ):
        navigate_to("watchlist")
        st.rerun()
with nav_c3:
    if st.button(
        f"👁️ Watched ({len(watched_items)})",
        key="top_nav_watched",
        type="primary" if st.session_state.current_nav == "watched" else "secondary",
        use_container_width=True,
    ):
        navigate_to("watched")
        st.rerun()
with nav_c4:
    if st.button(
        "🧬 Profile",
        key="top_nav_profile",
        type="primary" if st.session_state.current_nav == "profile" else "secondary",
        use_container_width=True,
    ):
        navigate_to("profile")
        st.rerun()
with nav_search:
    with st.form(key="top_search_form", border=False):
        s_col1, s_col2 = st.columns([4, 1.2])
        with s_col1:
            top_q = st.text_input(
                "Search",
                placeholder="Search movies by title...",
                label_visibility="collapsed",
                key="top_search_input",
            )
        with s_col2:
            if st.form_submit_button("🔍 Go", use_container_width=True) and top_q.strip():
                perform_search(top_q)
                st.rerun()

st.divider()


# ==============================================================================
# VIEW 1: HOME PAGE (Personalized + Watchlist Shelf + Top-Rated Discovery)
# ==============================================================================
if st.session_state.current_nav == "home":
    st.markdown("<div class='main-title'>🎬 Welcome to CineMatch</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-title'>Discover top-rated classics and personalized recommendations powered by NLP content filtering.</div>",
        unsafe_allow_html=True,
    )

    total_interacted = len(watched_items) + len(watchlist_items)

    if total_interacted == 0:
        st.info(
            "💡 **Unlock Personalized Recommendations:** You haven't added any movies to your **Watched 👁️** or **Watchlist 📌** yet. "
            "Mark films or search titles to teach CineMatch your taste profile!"
        )
    else:
        # 1. "Recommended For You" Shelf
        st.markdown("### ✨ Recommended For You")
        st.caption("Personalized picks inferred from your Watched (1.0) and Watchlist (0.6) history + metadata taste profile.")

        personalized_recs = recommender.get_personalized_home_recommendations(memory, top_n=15)
        if personalized_recs:
            prefetch_posters(personalized_recs)
            num_cols = 5
            for row_start in range(0, len(personalized_recs), num_cols):
                row_items = personalized_recs[row_start : row_start + num_cols]
                cols = st.columns(num_cols)
                for j, movie in enumerate(row_items):
                    mid = movie["id"]
                    with cols[j]:
                        st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                        status = memory.get_status(mid)
                        status_label = memory.get_status_display(mid)

                        st.markdown(f"<div class='badge-reason' title='{movie['reason']}'>💡 {movie['reason']}</div>", unsafe_allow_html=True)
                        st.markdown(
                            f"<div class='movie-title-clamp' title='{movie['title']}'>{movie['title']} ({movie['release_year']})</div>",
                            unsafe_allow_html=True,
                        )
                        st.markdown(render_status_badge(status, status_label), unsafe_allow_html=True)
                        st.caption(f"⭐ **{movie['vote_average']}/10** · Match: **{movie['match_percent']}%**")

                        if st.button("Details ➡️", key=f"home_rec_view_{mid}_{row_start + j}", type="primary", use_container_width=True):
                            navigate_to("movie_detail", movie_id=mid)
                            st.rerun()

                        b1, b2 = st.columns(2)
                        with b1:
                            if status != "watchlist":
                                if st.button("📌", key=f"home_rec_wl_{mid}_{row_start + j}", help="Add to Watchlist", use_container_width=True):
                                    memory.set_status(mid, movie["title"], "watchlist", movie_data=movie)
                                    st.rerun()
                        with b2:
                            if status != "watched":
                                if st.button("👁️", key=f"home_rec_wd_{mid}_{row_start + j}", help="Mark as Watched", use_container_width=True):
                                    memory.set_status(mid, movie["title"], "watched", movie_data=movie)
                                    st.rerun()
            st.divider()

        # 2. "From Your Watchlist" Quick-Pick Shelf
        if watchlist_items:
            st.markdown("### 📌 From Your Watchlist")
            st.caption("Quick picks saved to watch later.")
            quick_movies = [m for item in watchlist_items[:5] if (m := recommender.get_movie_by_id(item["movie_id"]))]
            if quick_movies:
                prefetch_posters(quick_movies)
                wl_cols = st.columns(min(len(quick_movies), 5))
                for i, movie in enumerate(quick_movies):
                    mid = movie["id"]
                    with wl_cols[i]:
                        st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                        st.markdown(
                            f"<div class='movie-title-clamp' title='{movie['title']}'>{movie['title']} ({movie['release_year']})</div>",
                            unsafe_allow_html=True,
                        )
                        st.caption(f"⭐ {movie['vote_average']}/10")
                        c_b1, c_b2 = st.columns(2)
                        with c_b1:
                            if st.button("View", key=f"home_wl_view_{mid}_{i}", use_container_width=True):
                                navigate_to("movie_detail", movie_id=mid)
                                st.rerun()
                        with c_b2:
                            if st.button("👁️", key=f"home_wl_wd_{mid}_{i}", help="Mark as Watched", use_container_width=True):
                                memory.set_status(mid, movie["title"], "watched", movie_data=movie)
                                st.rerun()
            st.divider()

    # 3. "Top Rated Classics & Popular" Shelf
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.subheader("🔥 Top-Rated Discovery (IMDb Weighted Formula)")
        st.caption("Filtered using IMDb's formula with 80th-percentile minimum vote threshold.")
    with col_h2:
        top_count = st.slider("Show movies:", min_value=5, max_value=25, value=15, step=5, key="home_top_slider")

    top_movies = recommender.get_top_rated_movies(top_n=top_count)
    prefetch_posters(top_movies)

    num_cols = 5
    for row_start in range(0, len(top_movies), num_cols):
        row_items = top_movies[row_start : row_start + num_cols]
        cols = st.columns(num_cols)
        for j, movie in enumerate(row_items):
            mid = movie["id"]
            with cols[j]:
                st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                status = memory.get_status(mid)
                status_label = memory.get_status_display(mid)

                st.markdown(
                    f"<div class='movie-title-clamp' title='{movie['title']}'>{movie['title']} ({movie['release_year']})</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(render_status_badge(status, status_label), unsafe_allow_html=True)
                st.caption(f"⭐ **{movie['vote_average']}/10** · {movie['genres'][:28]}")

                if st.button("View Movie ➡️", key=f"home_top_view_{mid}_{row_start + j}", use_container_width=True):
                    navigate_to("movie_detail", movie_id=mid)
                    st.rerun()


# ==============================================================================
# VIEW 2: SEARCH RESULTS VIEW (With Client-Side Sort/Filter & 2-Column Cards)
# ==============================================================================
elif st.session_state.current_nav == "search_results":
    query = st.session_state.search_query
    raw_results = st.session_state.search_results

    col_hdr1, col_hdr2 = st.columns([4, 1])
    with col_hdr1:
        st.markdown(f"<div class='main-title'>🔍 Search Results for *'{query}'*</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub-title'>Found <b>{len(raw_results)}</b> matching movie(s).</div>", unsafe_allow_html=True)
    with col_hdr2:
        if st.button("⬅️ Back", key="search_back_btn", use_container_width=True):
            navigate_back()
            st.rerun()

    if not raw_results:
        st.warning(f"No movies found matching '{query}'. Try a different title or keyword.")
        if st.button("Return to Home", key="search_empty_home"):
            navigate_to("home")
            st.rerun()
    else:
        # Client-side Sort & Filter bar
        f_col1, f_col2, _ = st.columns([1.5, 1.5, 3])
        with f_col1:
            sort_mode = st.selectbox("Sort by:", ["Best Match", "Highest Rated", "Newest"], key="search_sort_mode")
        with f_col2:
            filter_mode = st.selectbox("Filter:", ["All", "Hide Watched"], key="search_filter_mode")

        display_results = list(raw_results)
        if filter_mode == "Hide Watched":
            display_results = [m for m in display_results if memory.get_status(m["id"]) != "watched"]

        if sort_mode == "Highest Rated":
            display_results.sort(key=lambda m: float(m.get("vote_average", 0.0)), reverse=True)
        elif sort_mode == "Newest":
            display_results.sort(key=lambda m: str(m.get("release_date", "")), reverse=True)

        if not display_results:
            st.info("All matching results are currently hidden by your 'Hide Watched' filter.")
        else:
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
                                st.caption(f"🏷️ {movie['genres']}")
                                st.write(movie.get("overview_snippet", ""))
                                if st.button("View Details ➡️", key=f"search_view_{mid}_{row_start + j}", type="primary"):
                                    navigate_to("movie_detail", movie_id=mid)
                                    st.rerun()


# ==============================================================================
# VIEW 3: DEDICATED MOVIE DETAIL PAGE & THREE-STATE TRACKING
# ==============================================================================
elif st.session_state.current_nav == "movie_detail" and st.session_state.selected_movie_id is not None:
    target, recommendations = recommender.get_recommendations(st.session_state.selected_movie_id, top_n=10)

    if not target:
        st.error("Movie not found.")
    else:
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

        # Hero Layout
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

            # Three-State Tracking Controls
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
                    memory.set_status(target["id"], target["title"], "watched", movie_data=target)
                    st.rerun()
            with btn_c2:
                if st.button(
                    "✅ On Watchlist" if curr_status == "watchlist" else "📌 Add Watchlist",
                    key=f"detail_wl_{target['id']}",
                    type="primary" if curr_status == "watchlist" else "secondary",
                    use_container_width=True,
                ):
                    memory.set_status(target["id"], target["title"], "watchlist", movie_data=target)
                    st.rerun()
            with btn_c3:
                if st.button("🔄 Reset", key=f"detail_def_{target['id']}", use_container_width=True):
                    memory.set_status(target["id"], target["title"], "default", movie_data=target)
                    st.rerun()

            st.markdown(f"**Current State:** {render_status_badge(curr_status, curr_label)}", unsafe_allow_html=True)

        st.markdown("### 📖 Overview")
        st.write(target["overview"])

        st.divider()
        st.markdown(f"### 🎯 Similar Movies to *'{target['title']}'*")
        st.caption("Computed in real-time via sparse TF-IDF & Cosine Similarity.")

        rec_cols_count = 5
        for row_start in range(0, len(recommendations), rec_cols_count):
            rec_row = recommendations[row_start : row_start + rec_cols_count]
            rec_cols = st.columns(rec_cols_count)
            for j, rec in enumerate(rec_row):
                rid = rec["id"]
                with rec_cols[j]:
                    st.image(get_poster_url(rid, rec["title"]), use_container_width=True)
                    st.markdown(
                        f"<div class='movie-title-clamp' title='{rec['title']}'>{rec['title']} ({rec['release_year']})</div>",
                        unsafe_allow_html=True,
                    )
                    r_status = memory.get_status(rid)
                    r_label = memory.get_status_display(rid)
                    st.markdown(render_status_badge(r_status, r_label), unsafe_allow_html=True)
                    st.caption(f"🔥 **{rec['match_percent']}% Match** · ⭐ {rec['vote_average']}/10")

                    if st.button("View Movie ➡️", key=f"detail_sim_{rid}_{row_start + j}", use_container_width=True):
                        navigate_to("movie_detail", movie_id=rid)
                        st.rerun()


# ==============================================================================
# VIEW 4: WATCHLIST VIEW
# ==============================================================================
elif st.session_state.current_nav == "watchlist":
    st.markdown("<div class='main-title'>📌 My Watchlist</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Movies you've saved to watch later.</div>", unsafe_allow_html=True)

    if not watchlist_items:
        st.info("Your Watchlist is empty. Browse movies from the Home page or Search and add some!")
    else:
        wl_movies = [m for item in watchlist_items if (m := recommender.get_movie_by_id(item["movie_id"]))]
        prefetch_posters(wl_movies)
        st.write(f"You have **{len(wl_movies)}** movie(s) saved:")

        num_cols = 5
        for row_start in range(0, len(wl_movies), num_cols):
            row_items = wl_movies[row_start : row_start + num_cols]
            cols = st.columns(num_cols)
            for j, movie in enumerate(row_items):
                mid = movie["id"]
                with cols[j]:
                    st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                    st.markdown(
                        f"<div class='movie-title-clamp' title='{movie['title']}'>{movie['title']} ({movie['release_year']})</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"⭐ {movie['vote_average']}/10")
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Open", key=f"wl_open_{mid}_{row_start + j}", use_container_width=True):
                            navigate_to("movie_detail", movie_id=mid)
                            st.rerun()
                    with b2:
                        if st.button("❌", key=f"wl_rm_{mid}_{row_start + j}", help="Remove from Watchlist", use_container_width=True):
                            memory.set_status(mid, movie["title"], "default", movie_data=movie)
                            st.rerun()


# ==============================================================================
# VIEW 5: WATCHED HISTORY VIEW
# ==============================================================================
elif st.session_state.current_nav == "watched":
    st.markdown("<div class='main-title'>👁️ Watched Movies</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Movies you have already seen. These shape your personalized recommendations.</div>", unsafe_allow_html=True)

    if not watched_items:
        st.info("No watched movies logged yet. Mark movies as Watched to build your recommendation profile!")
    else:
        wd_movies = []
        for item in watched_items:
            m = recommender.get_movie_by_id(item["movie_id"])
            if m:
                m_copy = dict(m)
                m_copy["_updated_at"] = item.get("updated_at", "")
                wd_movies.append(m_copy)

        prefetch_posters(wd_movies)
        st.write(f"You have watched **{len(wd_movies)}** movie(s):")

        num_cols = 5
        for row_start in range(0, len(wd_movies), num_cols):
            row_items = wd_movies[row_start : row_start + num_cols]
            cols = st.columns(num_cols)
            for j, movie in enumerate(row_items):
                mid = movie["id"]
                with cols[j]:
                    st.image(get_poster_url(mid, movie["title"]), use_container_width=True)
                    st.markdown(
                        f"<div class='movie-title-clamp' title='{movie['title']}'>{movie['title']} ({movie['release_year']})</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"⭐ {movie['vote_average']}/10 · Seen: {movie.get('_updated_at', '')[:10]}")
                    if st.button("View Movie", key=f"wd_open_{mid}_{row_start + j}", use_container_width=True):
                        navigate_to("movie_detail", movie_id=mid)
                        st.rerun()


# ==============================================================================
# VIEW 6: USER TASTE PROFILE & MEMORY RESET
# ==============================================================================
elif st.session_state.current_nav == "profile":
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
    with col1:
        st.subheader("🎭 Top Genres")
        if fav_genres:
            max_g = fav_genres[0][1] or 1
            for genre, weight in fav_genres:
                st.write(f"**{genre}** ({weight})")
                st.progress(min(1.0, weight / max_g))
        else:
            st.info("Mark movies as watched to learn your favorite genres.")

    with col2:
        st.subheader("🎬 Top Directors")
        if fav_directors:
            max_d = fav_directors[0][1] or 1
            for director, weight in fav_directors:
                st.write(f"**{director}** ({weight})")
                st.progress(min(1.0, weight / max_d))
        else:
            st.info("Mark movies as watched to learn your favorite directors.")

    with col3:
        st.subheader("🌟 Top Actors")
        if fav_actors:
            max_a = fav_actors[0][1] or 1
            for actor, weight in fav_actors:
                st.write(f"**{actor}** ({weight})")
                st.progress(min(1.0, weight / max_a))
        else:
            st.info("Mark movies as watched to learn your favorite actors.")

    st.divider()
    st.markdown("### 📜 Recent Activity History")
    recent_interactions = list(reversed(memory.data.get("interaction_history", [])))[:12]
    if recent_interactions:
        for event in recent_interactions:
            action = event.get("action", "activity")
            title = event.get("query") or f"Movie ID {event.get('movie_id')}"
            ts = event.get("timestamp", "")[:19].replace("T", " ")
            st.text(f"[{ts}] {action.upper()}: {title}")
    else:
        st.caption("No interaction logs recorded yet.")

    st.divider()
    st.markdown("### ⚠️ Manage User Memory")
    if not st.session_state.confirm_reset_memory:
        if st.button("🗑️ Reset User Memory", key="btn_reset_memory_step1", type="secondary"):
            st.session_state.confirm_reset_memory = True
            st.rerun()
    else:
        st.warning("Are you sure? This will clear all Watched movies, Watchlist items, learned taste affinities, and activity logs.")
        r_c1, r_c2, _ = st.columns([1.5, 1.5, 4])
        with r_c1:
            if st.button("⚠️ Yes, Clear Everything", key="btn_reset_memory_confirm", type="primary", use_container_width=True):
                memory.reset_memory()
                st.session_state.confirm_reset_memory = False
                st.success("User memory has been reset!")
                st.rerun()
        with r_c2:
            if st.button("Cancel", key="btn_reset_memory_cancel", use_container_width=True):
                st.session_state.confirm_reset_memory = False
                st.rerun()
