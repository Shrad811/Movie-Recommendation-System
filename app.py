"""Streamlit Web Application for Movie Recommendation System."""

import os
import sys
import streamlit as st

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.memory_manager import MemoryManager
from src.recommender import MovieRecommender
from src.tmdb_client import get_movie_poster_url

st.set_page_config(
    page_title="CineMatch - Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .movie-card {
        background: #1e293b;
        border-radius: 10px;
        padding: 14px;
        margin-bottom: 15px;
        border: 1px solid #334155;
    }
    .badge-status-watched {
        background-color: #065f46;
        color: #34d399;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-status-watchlist {
        background-color: #1e3a8a;
        color: #60a5fa;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-status-default {
        background-color: #334155;
        color: #94a3b8;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 0.8rem;
    }
    .metric-pill {
        background: #0f172a;
        padding: 4px 10px;
        border-radius: 6px;
        display: inline-block;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-reason {
        background-color: rgba(59, 130, 246, 0.15);
        color: #93c5fd;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 4px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 500;
        display: inline-block;
        margin-top: 4px;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_engine():
    """Cache and initialize Recommender and MemoryManager."""
    mem = MemoryManager()
    rec = MovieRecommender()
    return mem, rec


memory, recommender = get_engine()

# Initialize Session State
if "selected_movie_id" not in st.session_state:
    st.session_state.selected_movie_id = None
if "current_nav" not in st.session_state:
    st.session_state.current_nav = "🏠 Home"
if "previous_nav" not in st.session_state:
    st.session_state.previous_nav = "🏠 Home"
if "search_query" not in st.session_state:
    st.session_state.search_query = ""
if "search_results" not in st.session_state:
    st.session_state.search_results = []


def perform_search(query: str):
    """Execute search returning up to 15 matches and transition to Search Results View."""
    clean_query = query.strip()
    if clean_query:
        # Log search action without logging view_page yet
        memory.log_interaction("search", query=clean_query)
        results = recommender.search_movies(clean_query, limit=15)
        st.session_state.search_query = clean_query
        st.session_state.search_results = results
        st.session_state.current_nav = "🔍 Search Results"


def select_movie(movie_id: int, from_nav: str = None):
    """Select a movie to open in Movie Detail Page, recording navigation source."""
    st.session_state.selected_movie_id = movie_id
    st.session_state.previous_nav = from_nav or st.session_state.current_nav
    st.session_state.current_nav = "🎬 Movie Details"


# Sidebar Navigation & Search Form
with st.sidebar:
    st.title("🎬 CineMatch")
    st.caption("AI-Powered Movie Recommendations")

    watchlist_items = memory.get_watchlist()
    watched_items = memory.get_watched()

    # Sidebar Search Form
    with st.form(key="sidebar_search_form"):
        side_q = st.text_input("🔍 Quick Search:", placeholder="e.g. Avatar, Batman...", value="")
        search_clicked = st.form_submit_button("Search (Up to 15)")
        if search_clicked and side_q.strip():
            perform_search(side_q)
            st.rerun()

    st.divider()

    nav_options = [
        "🏠 Home",
        "🔍 Search & Discover",
    ]
    if st.session_state.search_results or st.session_state.current_nav == "🔍 Search Results":
        nav_options.append("🔍 Search Results")
    if st.session_state.selected_movie_id is not None:
        nav_options.append("🎬 Movie Details")

    nav_options.extend([
        f"📌 Watchlist ({len(watchlist_items)})",
        f"👁️ Watched ({len(watched_items)})",
        "🧬 Taste Profile",
    ])

    # Determine default index
    current_index = nav_options.index(st.session_state.current_nav) if st.session_state.current_nav in nav_options else 0
    selected_nav = st.radio("Navigation", nav_options, index=current_index)
    if selected_nav != st.session_state.current_nav:
        st.session_state.current_nav = selected_nav

    st.divider()
    st.markdown("### 🔍 Jump to Title")
    all_titles = recommender.movie_name_list
    quick_choice = st.selectbox("Direct Title Lookup:", ["-- Select a Title --"] + sorted(all_titles), index=0)
    if quick_choice != "-- Select a Title --":
        movie = recommender.get_movie_by_title(quick_choice)
        if movie:
            select_movie(movie["id"], from_nav=st.session_state.current_nav)
            st.rerun()


# ==============================================================================
# VIEW 1: HOME PAGE (Multi-Section: Personalized + Watchlist Shelf + Top-Rated)
# ==============================================================================
if st.session_state.current_nav == "🏠 Home":
    st.markdown("<div class='main-title'>🎬 Welcome to CineMatch</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Discover top-rated classics and personalized recommendations powered by NLP content filtering.</div>", unsafe_allow_html=True)

    # Home Quick Search Bar
    with st.form(key="home_search_bar"):
        col_s1, col_s2 = st.columns([5, 1])
        with col_s1:
            home_q = st.text_input("Search films by title or keyword:", placeholder="e.g., The Matrix, Avengers, Interstellar...", label_visibility="collapsed")
        with col_s2:
            submit_home_search = st.form_submit_button("Search 🔍")
        if submit_home_search and home_q.strip():
            perform_search(home_q)
            st.rerun()

    st.divider()

    # 1. Cold-Start Check vs Personalized Shelf
    watched_items = memory.get_watched()
    watchlist_items = memory.get_watchlist()
    total_interacted = len(watched_items) + len(watchlist_items)

    if total_interacted == 0:
        st.info("💡 **Unlock Personalized Recommendations:** You haven't added any movies to your **Watched 👁️** or **Watchlist 📌** yet. Mark films or search titles to teach CineMatch your taste profile!")
    else:
        # 2. "Recommended For You" Shelf
        st.markdown("### ✨ Recommended For You")
        st.caption("Personalized picks dynamically inferred from your Watched movies (weight: 1.0) and Watchlist (weight: 0.6), boosted by your metadata taste profile.")

        personalized_recs = recommender.get_personalized_home_recommendations(memory, top_n=12)

        if personalized_recs:
            cols = st.columns(3)
            for i, movie in enumerate(personalized_recs):
                col = cols[i % 3]
                with col:
                    poster_url = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
                    st.image(poster_url, width="stretch")
                    status = memory.get_status(movie["id"])
                    status_label = memory.get_status_display(movie["id"])
                    status_color = "badge-status-watched" if status == "watched" else ("badge-status-watchlist" if status == "watchlist" else "badge-status-default")

                    # Attribution reason badge
                    st.markdown(f"<div class='badge-reason'>💡 {movie['reason']}</div>", unsafe_allow_html=True)
                    st.markdown(f"**{movie['title']}** ({movie['release_year']}) <span class='{status_color}'>{status_label}</span>", unsafe_allow_html=True)
                    st.caption(f"⭐ **{movie['vote_average']}/10** · Match: **{movie['match_percent']}%** · 🏷️ *{movie['genres']}*")

                    # Quick actions row
                    act_col1, act_col2, act_col3 = st.columns([1.4, 1.2, 1.2])
                    with act_col1:
                        if st.button("Details ➡️", key=f"rec_home_{movie['id']}_{i}", type="primary"):
                            select_movie(movie["id"], from_nav="🏠 Home")
                            st.rerun()
                    with act_col2:
                        if status != "watchlist":
                            if st.button("📌 Save", key=f"rec_wl_{movie['id']}_{i}", help="Add to Watchlist"):
                                memory.set_status(movie["id"], movie["title"], "watchlist", movie_data=movie)
                                st.rerun()
                    with act_col3:
                        if status != "watched":
                            if st.button("👁️ Seen", key=f"rec_wd_{movie['id']}_{i}", help="Mark as Watched"):
                                memory.set_status(movie["id"], movie["title"], "watched", movie_data=movie)
                                st.rerun()
                    st.divider()

        # 3. "From Your Watchlist" Quick-Pick Shelf (when Watchlist >= 1)
        if watchlist_items:
            st.markdown("### 📌 From Your Watchlist")
            st.caption("Quick picks saved to watch later. Resume or mark them as watched directly!")

            quick_picks = watchlist_items[:5]
            wl_cols = st.columns(len(quick_picks))
            for i, item in enumerate(quick_picks):
                movie = recommender.get_movie_by_id(item["movie_id"])
                if movie:
                    with wl_cols[i]:
                        poster = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
                        st.image(poster, width="stretch")
                        st.markdown(f"**{movie['title']}** ({movie['release_year']})")
                        st.caption(f"⭐ {movie['vote_average']}/10")
                        c_b1, c_b2 = st.columns(2)
                        with c_b1:
                            if st.button("View", key=f"wl_shelf_v_{movie['id']}_{i}"):
                                select_movie(movie["id"], from_nav="🏠 Home")
                                st.rerun()
                        with c_b2:
                            if st.button("👁️", key=f"wl_shelf_w_{movie['id']}_{i}", help="Mark as Watched"):
                                memory.set_status(movie["id"], movie["title"], "watched", movie_data=movie)
                                st.rerun()
            st.divider()

    # 4. "Top Rated Classics & Popular" Shelf
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.subheader("🔥 Top-Rated Discovery (IMDb Weighted Formula)")
        st.caption("Filtered using IMDb's formula with 80th-percentile minimum vote threshold to highlight true crowd favorites.")
    with col_h2:
        top_count = st.slider("Number of movies to show:", min_value=6, max_value=24, value=12, step=3)

    top_movies = recommender.get_top_rated_movies(top_n=top_count)

    # Render in 3 columns grid
    cols = st.columns(3)
    for i, movie in enumerate(top_movies):
        col = cols[i % 3]
        with col:
            poster_url = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
            st.image(poster_url, width="stretch")
            status = memory.get_status(movie["id"])
            status_label = memory.get_status_display(movie["id"])

            st.markdown(f"**{movie['title']}** ({movie['release_year']})")
            st.markdown(f"⭐ **{movie['vote_average']}/10** · 🏷️ *{movie['genres']}*")

            status_color = "badge-status-watched" if status == "watched" else ("badge-status-watchlist" if status == "watchlist" else "badge-status-default")
            st.markdown(f"<span class='{status_color}'>{status_label}</span>", unsafe_allow_html=True)

            if st.button("View Movie & Similar ➡️", key=f"home_view_{movie['id']}_{i}"):
                select_movie(movie["id"], from_nav="🏠 Home")
                st.rerun()
            st.divider()


# ==============================================================================
# VIEW 2: SEARCH & DISCOVER (Input View)
# ==============================================================================
elif st.session_state.current_nav == "🔍 Search & Discover":
    st.markdown("<div class='main-title'>🔍 Search Movies</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Search any movie by title or keywords. Shows a ranked list of up to 15 matches.</div>", unsafe_allow_html=True)

    with st.form(key="search_discover_form"):
        col_in, col_btn = st.columns([4, 1])
        with col_in:
            query_input = st.text_input("Enter movie title:", value=st.session_state.search_query, placeholder="e.g. Spider-Man, Star Wars, Batman...", label_visibility="collapsed")
        with col_btn:
            submit_search = st.form_submit_button("Search Matches (Max 15) 🔍")

        if submit_search and query_input.strip():
            perform_search(query_input)
            st.rerun()

    if st.session_state.search_results:
        st.info(f"You have active search results for **'{st.session_state.search_query}'** ({len(st.session_state.search_results)} movies).")
        if st.button("Go to Search Results ➡️"):
            st.session_state.current_nav = "🔍 Search Results"
            st.rerun()


# ==============================================================================
# VIEW 3: DEDICATED SEARCH RESULTS VIEW (Up to 15 Matches)
# ==============================================================================
elif st.session_state.current_nav == "🔍 Search Results":
    query = st.session_state.search_query
    results = st.session_state.search_results

    col_hdr1, col_hdr2 = st.columns([4, 1])
    with col_hdr1:
        st.markdown(f"<div class='main-title'>🔍 Search Results for *'{query}'*</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='sub-title'>Found <b>{len(results)}</b> matching movie(s) (ranked by exact/prefix matches and relevance).</div>", unsafe_allow_html=True)
    with col_hdr2:
        if st.button("⬅️ Back to Home", key="btn_back_home_from_results"):
            st.session_state.current_nav = "🏠 Home"
            st.rerun()

    if not results:
        st.warning(f"No movies found matching '{query}'. Please try a different title or keyword.")
        if st.button("Return to Home Page"):
            st.session_state.current_nav = "🏠 Home"
            st.rerun()
    else:
        st.caption("Click on any movie to open its full details and recommendations:")
        # Render clean cards for all results up to 50
        for i, movie in enumerate(results):
            with st.container():
                col_poster, col_info, col_action = st.columns([1, 4, 1.5])
                with col_poster:
                    poster = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
                    st.image(poster, width="stretch")
                with col_info:
                    status = memory.get_status(movie["id"])
                    status_label = memory.get_status_display(movie["id"])
                    status_color = "badge-status-watched" if status == "watched" else ("badge-status-watchlist" if status == "watchlist" else "badge-status-default")

                    st.markdown(f"### {i+1}. {movie['title']} ({movie['release_year']}) <span class='{status_color}'>{status_label}</span>", unsafe_allow_html=True)
                    st.markdown(f"⭐ **{movie['vote_average']}/10** ({movie['vote_count']:,} votes) · 🎬 **Director:** {movie['director']} · 🏷️ *{movie['genres']}*")
                    overview_snip = movie.get("overview_snippet") or (movie.get("overview", "")[:180] + "...")
                    st.write(overview_snip)
                with col_action:
                    st.write("")
                    st.write("")
                    if st.button("View Details ➡️", key=f"res_view_{movie['id']}_{i}", type="primary"):
                        select_movie(movie["id"], from_nav="🔍 Search Results")
                        st.rerun()
                st.divider()


# ==============================================================================
# VIEW 4: DEDICATED MOVIE DETAIL PAGE & THREE-STATE TRACKING
# ==============================================================================
elif st.session_state.current_nav == "🎬 Movie Details" and st.session_state.selected_movie_id is not None:
    target, recommendations = recommender.get_recommendations(st.session_state.selected_movie_id, top_n=9)

    if not target:
        st.error("Movie not found.")
    else:
        # Log view_page interaction when movie page is viewed
        memory.log_interaction("view_page", movie_id=target["id"], query=target["title"])

        # Navigation Header: contextual back button
        col_back1, col_back2, col_spacer = st.columns([1.5, 1.2, 3])
        with col_back1:
            if st.session_state.previous_nav == "🔍 Search Results":
                if st.button("⬅️ Back to Search Results", key="detail_back_to_search"):
                    st.session_state.current_nav = "🔍 Search Results"
                    st.rerun()
            elif st.session_state.previous_nav and st.session_state.previous_nav != "🏠 Home":
                if st.button(f"⬅️ Back to {st.session_state.previous_nav}", key="detail_back_to_prev"):
                    st.session_state.current_nav = st.session_state.previous_nav
                    st.rerun()
        with col_back2:
            if st.button("🏠 Back to Home", key="detail_back_to_home"):
                st.session_state.current_nav = "🏠 Home"
                st.rerun()

        st.divider()

        # Movie Detail Layout
        col_poster, col_info = st.columns([1, 2])
        with col_poster:
            poster = get_movie_poster_url(target["id"], target["title"], target["release_year"])
            st.image(poster, width="stretch")

        with col_info:
            st.markdown(f"## {target['title']} ({target['release_year']})")
            if target.get("tagline"):
                st.markdown(f"*\"{target['tagline']}\"*")

            st.markdown(f"⭐ **Rating:** {target['vote_average']} / 10 ({target['vote_count']:,} votes)")
            st.markdown(f"🏷️ **Genres:** `{target['genres']}`")
            st.markdown(f"🎬 **Director:** **{target['director']}**")
            st.markdown(f"👥 **Cast:** {target['cast']}")
            st.markdown(f"⏱️ **Runtime:** {int(target['runtime'])} minutes")

            # Three-State Tracking Controls
            st.markdown("### 📌 Tracking Status:")
            curr_status = memory.get_status(target["id"])
            curr_label = memory.get_status_display(target["id"])

            btn_col1, btn_col2, btn_col3 = st.columns(3)
            with btn_col1:
                if st.button("👁️ Watched" if curr_status != "watched" else "✅ Watched", key="btn_watched", type="primary" if curr_status == "watched" else "secondary"):
                    memory.set_status(target["id"], target["title"], "watched", movie_data=target)
                    st.success("Marked as Watched! Taste profile updated.")
                    st.rerun()
            with btn_col2:
                if st.button("📌 On Watchlist" if curr_status != "watchlist" else "✅ On Watchlist", key="btn_watchlist", type="primary" if curr_status == "watchlist" else "secondary"):
                    memory.set_status(target["id"], target["title"], "watchlist", movie_data=target)
                    st.info("Added to Watchlist!")
                    st.rerun()
            with btn_col3:
                if st.button("🔄 Reset to Default", key="btn_default", type="secondary"):
                    memory.set_status(target["id"], target["title"], "default", movie_data=target)
                    st.warning("Reset to Default status.")
                    st.rerun()

            st.markdown(f"**Current State:** `{curr_label}`")

        # Overview Section
        st.markdown("### 📖 Overview")
        st.write(target["overview"])

        # Content-based Recommendations Section
        st.divider()
        st.markdown(f"### 🎯 Content-Based Recommendations for *'{target['title']}'*")
        st.caption("Computed in real-time using TF-IDF feature extraction on genres, keywords, tagline, cast, and director.")

        rec_cols = st.columns(3)
        for i, rec in enumerate(recommendations):
            r_col = rec_cols[i % 3]
            with r_col:
                r_poster = get_movie_poster_url(rec["id"], rec["title"], rec["release_year"])
                st.image(r_poster, width="stretch")
                st.markdown(f"**{rec['title']}** ({rec['release_year']})")
                st.markdown(f"🔥 **{rec['match_percent']}% Match** · ⭐ {rec['vote_average']}/10")
                st.caption(f"🏷️ {rec['genres']}")

                r_status = memory.get_status(rec["id"])
                r_label = memory.get_status_display(rec["id"])
                r_color = "badge-status-watched" if r_status == "watched" else ("badge-status-watchlist" if r_status == "watchlist" else "badge-status-default")
                st.markdown(f"<span class='{r_color}'>{r_label}</span>", unsafe_allow_html=True)

                if st.button("View Movie ➡️", key=f"rec_nav_{rec['id']}_{i}"):
                    select_movie(rec["id"], from_nav="🎬 Movie Details")
                    st.rerun()


# ==============================================================================
# VIEW 5: WATCHLIST VIEW
# ==============================================================================
elif st.session_state.current_nav.startswith("📌 Watchlist"):
    st.markdown("<div class='main-title'>📌 My Watchlist</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Movies you've saved to watch later.</div>", unsafe_allow_html=True)

    watchlist = memory.get_watchlist()
    if not watchlist:
        st.info("Your Watchlist is empty. Browse movies from the Home page or Search and click 'Add to Watchlist'!")
    else:
        st.write(f"You have **{len(watchlist)}** movie(s) saved:")
        cols = st.columns(3)
        for i, item in enumerate(watchlist):
            movie = recommender.get_movie_by_id(item["movie_id"])
            col = cols[i % 3]
            with col:
                if movie:
                    poster = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
                    st.image(poster, width="stretch")
                    st.markdown(f"**{movie['title']}** ({movie['release_year']})")
                    st.caption(f"⭐ {movie['vote_average']}/10 · {movie['genres']}")
                    col_b1, col_b2 = st.columns(2)
                    with col_b1:
                        if st.button("Open Details", key=f"wl_open_{movie['id']}_{i}"):
                            select_movie(movie["id"], from_nav="📌 Watchlist")
                            st.rerun()
                    with col_b2:
                        if st.button("Remove ❌", key=f"wl_remove_{movie['id']}_{i}"):
                            memory.set_status(movie["id"], movie["title"], "default", movie_data=movie)
                            st.rerun()


# ==============================================================================
# VIEW 6: WATCHED HISTORY VIEW
# ==============================================================================
elif st.session_state.current_nav.startswith("👁️ Watched"):
    st.markdown("<div class='main-title'>👁️ Watched Movies</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Movies you have already seen. These shape your taste profile affinities.</div>", unsafe_allow_html=True)

    watched = memory.get_watched()
    if not watched:
        st.info("No watched movies logged yet. Mark movies as Watched to see them here and build your recommendation profile!")
    else:
        st.write(f"You have watched **{len(watched)}** movie(s):")
        cols = st.columns(3)
        for i, item in enumerate(watched):
            movie = recommender.get_movie_by_id(item["movie_id"])
            col = cols[i % 3]
            with col:
                if movie:
                    poster = get_movie_poster_url(movie["id"], movie["title"], movie["release_year"])
                    st.image(poster, width="stretch")
                    st.markdown(f"**{movie['title']}** ({movie['release_year']})")
                    st.caption(f"⭐ {movie['vote_average']}/10 · Marked: {item['updated_at'][:10]}")
                    if st.button("View Movie", key=f"watched_open_{movie['id']}_{i}"):
                        select_movie(movie["id"], from_nav="👁️ Watched")
                        st.rerun()


# ==============================================================================
# VIEW 7: TASTE PROFILE VIEW
# ==============================================================================
elif st.session_state.current_nav == "🧬 Taste Profile":
    st.markdown("<div class='main-title'>🧬 Personalized Taste Profile</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Inferred from your interactions, Watched history, and Watchlist selections.</div>", unsafe_allow_html=True)

    profile = memory.get_user_profile()
    fav_genres = sorted(profile.get("favorite_genres", {}).items(), key=lambda x: x[1], reverse=True)[:8]
    fav_directors = sorted(profile.get("favorite_directors", {}).items(), key=lambda x: x[1], reverse=True)[:8]
    fav_actors = sorted(profile.get("favorite_actors", {}).items(), key=lambda x: x[1], reverse=True)[:8]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("🎭 Top Genres")
        if fav_genres:
            for genre, weight in fav_genres:
                st.markdown(f"- **{genre}** (Affinity: `{weight}`)")
        else:
            st.info("Mark movies as watched to learn your favorite genres.")

    with col2:
        st.subheader("🎬 Top Directors")
        if fav_directors:
            for director, weight in fav_directors:
                st.markdown(f"- **{director}** (Affinity: `{weight}`)")
        else:
            st.info("Mark movies as watched to learn your favorite directors.")

    with col3:
        st.subheader("🌟 Top Actors")
        if fav_actors:
            for actor, weight in fav_actors:
                st.markdown(f"- **{actor}** (Affinity: `{weight}`)")
        else:
            st.info("Mark movies as watched to learn your favorite actors.")

    st.divider()
    st.markdown("### 📜 Recent Activity History")
    recent_interactions = list(reversed(memory.data.get("interaction_history", [])))[:10]
    if recent_interactions:
        for event in recent_interactions:
            action = event.get("action", "activity")
            title = event.get("query") or event.get("title") or f"Movie ID {event.get('movie_id')}"
            ts = event.get("timestamp", "")[:19].replace("T", " ")
            st.text(f"[{ts}] {action.upper()}: {title}")
    else:
        st.caption("No interaction logs recorded yet.")
