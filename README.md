# 🎬 Movie Recommendation System

A modular, stateful Python Movie Recommendation application upgraded from [`Movie_Recommendation_System.ipynb`](file:///C:/Users/Shrad/.gemini/antigravity/scratch/movie-recommendation-system/Movie_Recommendation_System.ipynb).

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
- Backed by persistent storage in [`user_memory.json`](file:///C:/Users/Shrad/.gemini/antigravity/scratch/movie-recommendation-system/user_memory.json).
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
movie-recommendation-system/
├── Movie_Recommendation_System.ipynb  # Reference prototype notebook
├── data/
│   ├── movies.csv                    # Complete 4,803-row TMDB dataset
│   └── similarity_matrix.npz         # Cached similarity matrix for sub-second startup
├── src/
│   ├── __init__.py
│   ├── data_loader.py                # Dataset validation & auto-download
│   ├── memory_manager.py             # UserMemoryManager with schema & persistence
│   ├── recommender.py                # Core engine: TF-IDF + Cosine Sim + IMDb Ranking
│   └── tmdb_client.py                # Poster fetcher with fallback SVG cards
├── app.py                            # Streamlit Web Application
├── main.py                           # Interactive CLI Application
├── tests/
│   ├── __init__.py
│   ├── test_memory_manager.py        # Unit tests for 3-state tracking & persistence
│   └── test_recommender.py           # Unit tests verifying notebook recommendation parity
├── requirements.txt                  # Python dependencies
├── user_memory.json                  # Active user state & history (auto-created)
└── README.md
```

---

## 🛠️ Installation & Setup

1. **Activate your environment** and navigate to the project root:
   ```powershell
   cd C:\Users\Shrad\.gemini\antigravity\scratch\movie-recommendation-system
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 🖥️ Running the Application

### Option A: Streamlit Modern Web Application (Recommended)
Launch the interactive web UI:
```powershell
streamlit run app.py
```
Open your browser at `http://localhost:8501`. Features include:
- Visual movie poster cards for Top-Rated Discovery.
- Search with autocompletion across 4,803 films.
- One-click state toggle buttons (`Watched`, `Watchlist`, `Default`).
- Interactive Taste Profile visualizations.

### Option B: Interactive CLI Application
Run the command-line interface directly in your terminal:
```powershell
python main.py
```
Commands in CLI:
- `[1-15]`: Select movie from the Top-Rated list.
- `search <query>`: Fuzzy match title (e.g., `search iron man`).
- `watchlist`: View and manage saved movies.
- `watched`: Review your watched history.
- `profile`: Display your inferred taste profile.
- `q`: Exit.

---

## 🧪 Running Automated Tests

Run the test suite with `unittest`:
```powershell
python -m unittest discover -s tests -v
```
Tests cover:
- `test_default_status`, `test_set_status_transitions`, `test_persistence_across_instances`, and `test_profile_affinity_updates`.
- `test_dataset_loaded_properly`, `test_imdb_top_rated_movies` (80th percentile threshold), and `test_recommendations_parity_iron_man` (verifying exact output parity with notebook Cell 31).
