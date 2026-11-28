# CineMatch — Movie Recommendation System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20Cosine-F7931E?logo=scikitlearn&logoColor=white)

**CineMatch** is a modular, stateful Python movie discovery and recommendation application evolved from [`Movie_Recommendation_System.ipynb`](Movie_Recommendation_System.ipynb). It combines an NLP content-based filtering engine (`TfidfVectorizer` + sparse cosine similarity over `data/movies.csv`) with a persistent user taste profile, a three-state tracking workflow, an accessible CLI, and a responsive Streamlit web dashboard.

---

## Table of Contents

- [Features](#features)
- [How the Recommendation Engine Works](#how-the-recommendation-engine-works)
- [Accessibility & UX Design](#accessibility--ux-design)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [TMDB API Configuration (Optional)](#tmdb-api-configuration-optional)
- [Running the Application](#running-the-application)
- [Syncing Latest Movies (`update_dataset.py`)](#syncing-latest-movies-update_datasetpy)
- [Running Tests](#running-tests)
- [Troubleshooting](#troubleshooting)

---

## Features

- **Personalized Home Feed ("Recommended For You")**: Infers taste dynamically from your **Watched** (`weight = 1.0`) and **Watchlist** (`weight = 0.6`) movies, excludes already-tracked titles, and displays clear reason badges (e.g., *"Because you watched Inception"*).
- **Top-Rated Discovery (IMDb Weighted Formula)**: Ranks catalog favorites using IMDb's weighted score with an 80th-percentile minimum vote threshold and optional genre filtering.
- **High-Recall Multi-Match Search (`search_movies`)**: Prioritizes case-insensitive exact, prefix, and substring title matches sorted by `vote_count` and `popularity`, with `difflib.get_close_matches` fuzzy fallback up to 15 results.
- **Three-State Movie Tracking**: Track every film as `Default`, `On Watchlist`, or `Watched` from both the web dashboard and the CLI.
- **Persistent User Memory (`user_memory.json`)**: Learns favorite genres, directors, and top-billed actors in real time using atomic JSON writes and auto-migrates legacy tokenized profiles.
- **Concurrent TMDB Poster Fetching**: Fetches official `w500` posters concurrently with two-layer caching (Streamlit memory + `poster_cache.json`) and graceful dark-themed placeholders when offline or unconfigured.
- **Standalone TMDB Dataset Updater (`update_dataset.py`)**: Appends recent TMDB releases up to the current date with rate-limit backoff, timestamped CSV backups, and automatic TF-IDF cache invalidation.

---

## How the Recommendation Engine Works

1. **Content Representation**: Combines `genres`, `keywords`, `tagline`, `cast`, and `director` from `data/movies.csv` into a sparse TF-IDF matrix (`scipy.sparse.csr_matrix`) cached in `data/similarity_matrix.npz` and automatically rebuilt whenever `data/movies.csv` changes.
2. **Similar Movies (`get_recommendations`)**: Computes on-demand cosine similarity between the selected movie vector and all catalog vectors.
3. **Personalized Home Score (`get_personalized_home_recommendations`)**:
   ```text
   final_score = 0.75 * weighted_similarity + 0.15 * normalized_profile_affinity + 0.10 * (vote_average / 10)
   ```
4. **Top-Rated Discovery (`get_top_rated_movies`)**:
   ```text
   W = (v / (v + m)) * R + (m / (v + m)) * C
   ```
   where `v` = `vote_count`, `m` = 80th-percentile `vote_count`, `R` = `vote_average`, and `C` = catalog mean rating.

---

## Accessibility & UX Design

CineMatch is built to remain usable across browsers, keyboards, terminals, and screen readers:

- **Web Dashboard (`app.py`)**:
  - High-contrast status pills (`role="status"`) and visible `:focus-visible` keyboard focus outlines.
  - Descriptive button labels and tooltips instead of ambiguous icon-only controls.
  - Safe HTML attribute/text escaping (`html.escape`) so titles with apostrophes or special characters never break layout.
  - Sidebar quick navigation in addition to the persistent top bar, plus client-side genre, status, and sort filters.
- **Terminal CLI (`main.py`)**:
  - Dedicated `--plain` flag (and `NO_COLOR` / `CINEMATCH_PLAIN` environment support) that strips emojis and repeated banner punctuation for screen readers and plain terminals.
  - Supports both interactive exploration and one-shot non-interactive queries (`--search`, `--recommend`, `--top`).
  - Clean `Ctrl+C` / `EOF` handling without stack traces.

---

## Project Structure

```text
Movie-Recommendation-System/
├── Movie_Recommendation_System.ipynb  # Reference ML prototype notebook
├── data/
│   └── movies.csv                     # TMDB movie dataset
├── src/
│   ├── __init__.py                    # Package metadata
│   ├── data_loader.py                 # Dataset download fallback, deduplication & sanitization
│   ├── memory_manager.py              # Persistent 3-state tracking, affinities & interaction logs
│   ├── metadata_parser.py             # Multi-word actor & genre parsing helpers
│   ├── poster_service.py              # Thread-safe TMDB poster fetcher & batch prefetching
│   └── recommender.py                 # Sparse TF-IDF engine, cosine similarity & IMDb ranking
├── tests/
│   ├── __init__.py
│   ├── test_memory_manager.py         # Unit tests for 3-state tracking, parsing & migration
│   ├── test_poster_service.py         # Unit tests for poster caching & batch prefetching
│   ├── test_recommender.py            # Unit tests for TF-IDF parity, search & personalization
│   └── test_update_dataset.py         # Unit tests for TMDB sync, normalization & rate-limit retry
├── .streamlit/
│   └── secrets.toml.example           # Template for Streamlit secrets
├── .env.example                       # Template for TMDB_API_KEY
├── .gitignore                         # Excludes runtime state, caches, secrets & virtualenvs
├── app.py                             # Streamlit Web Dashboard
├── main.py                            # Interactive & scriptable CLI
├── update_dataset.py                  # Standalone TMDB dataset updater CLI
├── requirements.txt                   # Python package dependencies
└── README.md
```

> **Runtime files:** `user_memory.json`, `poster_cache.json`, `data/similarity_matrix.npz`, `.env`, and `.streamlit/secrets.toml` are generated or configured locally at runtime and excluded from Git via `.gitignore`.

---

## Quick Start

### Prerequisites
- Python **3.9+**
- `pip`

### 1. Clone and enter the repository
```bash
git clone https://github.com/Shrad811/Movie-Recommendation-System.git
cd Movie-Recommendation-System
```

### 2. Create and activate a virtual environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## TMDB API Configuration (Optional)

Live movie posters and `update_dataset.py` use a free [TMDB API key](https://www.themoviedb.org/settings/api). Without a key, the web dashboard renders clean dark-themed placeholder posters automatically.

**Option 1 — `.env` file (recommended for local CLI + Streamlit):**
```bash
cp .env.example .env
# Edit .env and set:
# TMDB_API_KEY="your_tmdb_api_key_here"
```

**Option 2 — Streamlit secrets (recommended for Streamlit Cloud):**
```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml and set:
# TMDB_API_KEY = "your_tmdb_api_key_here"
```

---

## Running the Application

### Option A: Streamlit Web Dashboard (Recommended)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

### Option B: Command-Line Interface (`main.py`)
**Interactive mode:**
```bash
python main.py
```

**Accessible plain-text mode (screen-reader friendly):**
```bash
python main.py --plain
```

**One-shot non-interactive commands:**
```bash
python main.py --search "Inception"
python main.py --recommend "Iron Man" --limit 5
python main.py --top 10 --plain
```

---

## Syncing Latest Movies (`update_dataset.py`)

Keep `data/movies.csv` current with popular TMDB releases:

```bash
# Preview what would be added without modifying data/movies.csv
python update_dataset.py --dry-run --pages 5

# Sync new movies released after the dataset's latest date
python update_dataset.py --pages 50 --min-votes 150
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--api-key` | env / `.env` / secrets | TMDB API key override |
| `--csv-path` | `data/movies.csv` | Target dataset CSV path |
| `--pages` | `50` | TMDB discover pages to fetch (20 movies/page, max 500) |
| `--min-votes` | `150` | Minimum vote count threshold |
| `--start-year` | Auto-detected | Override start year filter |
| `--end-date` | Today (`YYYY-MM-DD`) | Override end release date |
| `--workers` | `8` | Concurrent detail worker threads |
| `--update-existing` | `False` | Refresh ratings and popularity for existing movies |
| `--dry-run` | `False` | Simulate sync without modifying disk files |
| `--no-backup` | `False` | Skip creating a timestamped backup CSV |

---

## Running Tests

Run the full `unittest` suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

---

## Troubleshooting

- **`ModuleNotFoundError` when running `app.py` or tests**: Verify your virtual environment is activated and run `pip install -r requirements.txt`.
- **Placeholders shown instead of posters**: Confirm `TMDB_API_KEY` is set in `.env`, `.streamlit/secrets.toml`, or your shell environment, and check the sidebar status indicator in the Streamlit app.
- **Recommendations seem stale after updating `data/movies.csv`**: `MovieRecommender` checks `movies.csv` modification time against `data/similarity_matrix.npz` and rebuilds automatically; if needed, delete `data/similarity_matrix.npz` to force a rebuild.
