# 🎬 Movie Recommendation System

A modular, stateful Python Movie Recommendation application upgraded from [`Movie_Recommendation_System.ipynb`](Movie_Recommendation_System.ipynb).

The system preserves the machine learning pipeline from the notebook (NLP Content-Based Filtering using TF-IDF and Cosine Similarity on `data/movies.csv` across genres, keywords, tagline, cast, and director) while adding a curated **Home Page Discovery system**, a **Three-State Movie Tracking system**, an extensible **User Memory Manager**, an interactive **CLI**, and a modern **Streamlit Web Dashboard**.

---

## 🚀 Key Features

### 1. 🏠 Multi-Section Dynamic Home Page
- **Personalized "Recommended For You" Shelf**:
  - Dynamically infers taste from user's **Watched** list (`weight = 1.0`) and **Watchlist** (`weight = 0.6`).
  - Computes weighted average cosine similarity across all seed movies.
  - Applies a metadata affinity boost from `user_profile` (`0.75 * similarity + 0.15 * profile_affinity + 0.10 * normalized_rating`).
  - Automatically excludes already watched and saved movies.
  - **Reason Badges**: Generates clear attribution reasons (e.g., *"Because you watched Inception"* or *"Similar to Interstellar on your Watchlist"*).
  - **Quick Action Controls**: Directly mark movies as *Watched* or *Add to Watchlist* on the Home Page, triggering real-time recalculation of recommendations.
- **"From Your Watchlist" Shelf**: Quick-pick row of up to 5 saved movies to easily resume or mark seen.
- **Cold-Start Handling**: Friendly banner prompting users to search or mark films if neither list has items yet.
- **"Top-Rated Discovery" (IMDb Weighted Formula)**:
  - All-time crowd favorites computed using IMDb's formula with the 80th-percentile minimum vote threshold:
    $$W = \left(\frac{v}{v+m}\right) R + \left(\frac{m}{v+m}\right) C$$

### 2. 🎬 Movie Detail Page & 3-State Tracking
- **Rich Metadata**: Title, release year, director, cast, overview, tagline, runtime, and rating.
- **Three-State Tracking System**:
  - `Default` (Not interacted with / Unmarked)
  - `On Watchlist` (Saved to watch later)
  - `Watched` (Already watched by user)
- **Top Content Recommendations**: Real-time recommendations computed via the precomputed Cosine Similarity matrix with match percentages.

### 3. 🔍 Selectable Multi-Match Search (Up to 15 Results)
- **High Recall & Precision Search (`search_movies`)**:
  - Prioritizes case-insensitive exact title and prefix matches, followed by substring matches sorted by `vote_count` and `popularity`.
  - Supplements remaining slots up to 15 with `difflib.get_close_matches` fuzzy matching (cutoff 0.5) without duplicates.
- **Dedicated Search Results View**:
  - Submitting a search query presents an interactive list of up to 15 matching movies with title, year, genres, rating, director, status badge, and plot snippet.
  - User only transitions to a movie's detail page after explicitly selecting it.
  - Contextual **"← Back to Search Results"** button on the detail page to return to the active results list.

### 4. 🧬 Extensible User Memory & Preference System
- Backed by persistent storage in `user_memory.json` (auto-created at runtime and ignored by Git).
- **Data Schema**:
  ```json
  {
    "user_profile": {
      "favorite_genres": { "Action": 4, "Sci-Fi": 2 },
      "favorite_directors": { "Christopher Nolan": 2 },
      "favorite_actors": { "Leonardo DiCaprio": 2 }
    },
    "movie_states": {
      "<movie_id>": {
        "title": "Movie Title",
        "status": "watched | watchlist | default",
        "updated_at": "ISO-8601-timestamp"
      }
    },
    "interaction_history": [
      {
        "action": "search | view_page | status_change",
        "movie_id": 19995,
        "query": "Avatar",
        "timestamp": "ISO-8601-timestamp"
      }
    ]
  }
  ```
- **Real-Time Affinity Learning**: Marking movies as Watched or Watchlist dynamically updates the user's genre, director, and actor taste profile weights.

---

## 📁 Project Structure

```
Movie-Recommendation-System/
├── Movie_Recommendation_System.ipynb  # Reference prototype notebook
├── data/
│   └── movies.csv                    # 5,803-row TMDB dataset (synced up to 2026)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                # Dataset validation, deduplication & sanitization
│   ├── memory_manager.py             # MemoryManager with schema validation & persistence
│   ├── metadata_parser.py            # Multi-word actor & genre parsing helpers
│   ├── poster_service.py             # Thread-safe TMDB poster fetcher & concurrent prefetching
│   └── recommender.py                # Core engine: Sparse TF-IDF + Cosine Sim + IMDb Ranking
├── tests/
│   ├── __init__.py
│   ├── test_memory_manager.py        # Unit tests for 3-state tracking, migration & reset
│   ├── test_poster_service.py        # Unit tests for TMDB poster caching & batch prefetching
│   ├── test_recommender.py           # Unit tests for sparse TF-IDF, parity & cache invalidation
│   └── test_update_dataset.py        # Unit tests for TMDB dataset sync & rate-limit backoff
├── .streamlit/
│   └── secrets.toml.example          # Template for Streamlit secrets
├── .env.example                      # Template for TMDB_API_KEY
├── .gitignore                        # Ignores runtime state, caches, secrets & venvs
├── app.py                            # Streamlit Web Application
├── main.py                           # Interactive CLI Application
├── update_dataset.py                 # Standalone TMDB dataset updater CLI (syncs up to 2026)
├── requirements.txt                  # Python dependencies
└── README.md
```

> **Note:** Runtime files (`user_memory.json`, `poster_cache.json`, `data/similarity_matrix.npz`, `.env`, and `.streamlit/secrets.toml`) are generated or configured locally at runtime and are excluded from version control via `.gitignore`.

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Shrad811/Movie-Recommendation-System.git
   cd Movie-Recommendation-System
   ```

2. **Create and activate a virtual environment** *(recommended)*:
   ```bash
   python -m venv .venv
   # On macOS/Linux:
   source .venv/bin/activate
   # On Windows:
   .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure TMDB API Key (Optional, for Live Movie Posters & Dataset Sync)**:
   - Get a free API key at [themoviedb.org/settings/api](https://www.themoviedb.org/settings/api).
   - Create a `.env` file in the repository root (or `.streamlit/secrets.toml`):
     ```env
     TMDB_API_KEY="your_tmdb_api_key_here"
     ```
   - Without an API key, the app gracefully renders clean dark-themed placeholder posters.

---

## 🔄 Syncing Latest Movies (`update_dataset.py`)

Keep `data/movies.csv` up to date with popular and top-rated releases from TMDB:
```powershell
# Preview changes without modifying data/movies.csv
python update_dataset.py --dry-run --pages 5

# Sync new movies released after the dataset's latest date (up to 2026)
python update_dataset.py --pages 50 --min-votes 150
```
- Automatically saves a timestamped backup (`data/movies_backup_<YYYYMMDD_HHMMSS>.csv`) before modifying `data/movies.csv`.
- Pre-populates `poster_cache.json` concurrently so posters load instantaneously.
- `MovieRecommender` automatically invalidates and rebuilds its sparse TF-IDF cache whenever `data/movies.csv` changes.

---

## 🖥️ Running the Application

### Option A: Streamlit Modern Web Application (Recommended)
Launch the interactive web UI:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`. Features include:
- Persistent top navigation bar with live Watchlist/Watched counters and instant search.
- Multi-section Home Page with personalized recommendations, Watchlist quick-picks, and IMDb top-rated discovery.
- Client-side sort/filter bar on Search Results and 5-column responsive poster grids.
- Interactive Taste Profile progress bars and safe two-step Memory Reset.

### Option B: Interactive CLI Application
Run the command-line interface directly in your terminal:
```powershell
python main.py
```

---

## 🧪 Running Automated Tests

Run the full test suite with `unittest`:
```powershell
python -m unittest discover -s tests -v
```
