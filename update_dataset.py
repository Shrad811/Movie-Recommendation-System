"""TMDB Dataset Updater Script.

Fetches popular and top-rated movies released after the current dataset's latest date (up to 2026)
via the TMDB API, normalizes them to match the exact schema of data/movies.csv,
and safely appends them without duplicating existing movies.
"""

import argparse
import concurrent.futures
from datetime import date, datetime
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
import requests

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.poster_service import (
    POSTER_CACHE_FILE,
    _DISK_CACHE,
    _load_disk_cache,
    _save_disk_cache,
    get_tmdb_api_key,
)

DEFAULT_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "movies.csv")
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

EXPECTED_COLUMNS = [
    "index",
    "budget",
    "genres",
    "homepage",
    "id",
    "keywords",
    "original_language",
    "original_title",
    "overview",
    "popularity",
    "production_companies",
    "production_countries",
    "release_date",
    "revenue",
    "runtime",
    "spoken_languages",
    "status",
    "tagline",
    "title",
    "vote_average",
    "vote_count",
    "cast",
    "crew",
    "director",
]


def fetch_with_retry(
    session: requests.Session,
    url: str,
    params: Optional[Dict[str, Any]] = None,
    max_retries: int = 5,
    timeout: int = 10,
) -> Optional[Dict[str, Any]]:
    """Execute GET request with exponential backoff on HTTP 429 / rate limits."""
    for attempt in range(max_retries):
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                sleep_time = float(retry_after) if retry_after else (1.5 ** attempt)
                time.sleep(sleep_time)
                continue
            elif resp.status_code in (401, 403, 404):
                return None
            else:
                time.sleep(1.0)
        except requests.RequestException:
            time.sleep(1.0)
    return None


def get_dataset_info(csv_path: str = DEFAULT_CSV_PATH) -> Tuple[pd.DataFrame, Set[int], str, int]:
    """Inspect dataset and return (df, existing_ids, max_release_date, max_index)."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")

    df = pd.read_csv(csv_path)

    # Validate id column
    if "id" not in df.columns:
        raise ValueError("Dataset missing 'id' column.")

    existing_ids = set(df["id"].dropna().astype(int).tolist())

    # Find latest release date
    if "release_date" in df.columns:
        dates = df["release_date"].dropna().astype(str).str.strip()
        valid_dates = dates[dates.str.match(r"^\d{4}-\d{2}-\d{2}$")]
        max_date = valid_dates.max() if not valid_dates.empty else "2017-01-01"
    else:
        max_date = "2017-01-01"

    # Find max index
    if "index" in df.columns:
        max_index = int(df["index"].max()) if not df["index"].empty else len(df) - 1
    else:
        max_index = len(df) - 1

    return df, existing_ids, max_date, max_index


def normalize_tmdb_movie(details: Dict[str, Any], movie_index: int) -> Dict[str, Any]:
    """Normalize a TMDB movie details payload (with appended credits & keywords) to movies.csv schema."""
    # 1. Genres: space-separated
    genre_names = [g["name"] for g in details.get("genres", []) if "name" in g]
    genres_str = " ".join(genre_names)

    # 2. Keywords: space-separated
    kw_list = details.get("keywords", {}).get("keywords", [])
    kw_names = [k["name"] for k in kw_list if "name" in k]
    keywords_str = " ".join(kw_names)

    # 3. Cast: space-separated top 5 actors
    credits_data = details.get("credits", {})
    cast_list = credits_data.get("cast", [])
    top_cast = [c["name"] for c in cast_list[:5] if "name" in c]
    cast_str = " ".join(top_cast)

    # 4. Director: first crew member with job == 'Director'
    crew_list = credits_data.get("crew", [])
    director_name = ""
    for member in crew_list:
        if member.get("job") == "Director":
            director_name = member.get("name", "")
            break

    # 5. Production companies & countries & spoken languages as JSON strings
    prod_companies = json.dumps(details.get("production_companies", []))
    prod_countries = json.dumps(details.get("production_countries", []))
    spoken_langs = json.dumps(details.get("spoken_languages", []))
    crew_json = json.dumps(crew_list)

    return {
        "index": movie_index,
        "budget": int(details.get("budget", 0) or 0),
        "genres": genres_str,
        "homepage": details.get("homepage") or "",
        "id": int(details.get("id")),
        "keywords": keywords_str,
        "original_language": details.get("original_language") or "en",
        "original_title": details.get("original_title") or details.get("title") or "",
        "overview": details.get("overview") or "",
        "popularity": float(details.get("popularity", 0.0) or 0.0),
        "production_companies": prod_companies,
        "production_countries": prod_countries,
        "release_date": details.get("release_date") or "",
        "revenue": int(details.get("revenue", 0) or 0),
        "runtime": float(details.get("runtime") or 0.0),
        "spoken_languages": spoken_langs,
        "status": details.get("status") or "Released",
        "tagline": details.get("tagline") or "",
        "title": details.get("title") or "",
        "vote_average": float(details.get("vote_average", 0.0) or 0.0),
        "vote_count": int(details.get("vote_count", 0) or 0),
        "cast": cast_str,
        "crew": crew_json,
        "director": director_name,
    }


def discover_movie_ids(
    session: requests.Session,
    api_key: str,
    start_date: str,
    end_date: str,
    min_votes: int = 150,
    sort_by: str = "vote_count.desc",
    max_pages: int = 50,
) -> List[int]:
    """Query TMDB /discover/movie across pages, collecting matching movie IDs."""
    discovered_ids: List[int] = []
    seen = set()

    print(f"\n🔍 Discovering movies from {start_date} to {end_date} (min votes: {min_votes}, sort: {sort_by})...")

    for page in range(1, max_pages + 1):
        params = {
            "api_key": api_key,
            "sort_by": sort_by,
            "vote_count.gte": min_votes,
            "primary_release_date.gte": start_date,
            "primary_release_date.lte": end_date,
            "page": page,
        }
        data = fetch_with_retry(session, f"{TMDB_BASE_URL}/discover/movie", params=params)
        if not data:
            break

        results = data.get("results", [])
        if not results:
            break

        for item in results:
            mid = item.get("id")
            if mid and mid not in seen:
                seen.add(mid)
                discovered_ids.append(mid)

        total_pages = data.get("total_pages", 1)
        sys.stdout.write(f"\r  Discovered {len(discovered_ids)} candidate movies (Page {page}/{min(max_pages, total_pages)})...")
        sys.stdout.flush()

        if page >= total_pages:
            break

    print(f"\n  Done! Found {len(discovered_ids)} candidate movies via TMDB Discover.")
    return discovered_ids


def fetch_movie_detail(
    session: requests.Session,
    api_key: str,
    movie_id: int,
) -> Optional[Dict[str, Any]]:
    """Fetch movie details with appended credits and keywords."""
    url = f"{TMDB_BASE_URL}/movie/{movie_id}"
    params = {
        "api_key": api_key,
        "append_to_response": "credits,keywords",
    }
    return fetch_with_retry(session, url, params=params)


def create_backup(csv_path: str) -> str:
    """Create timestamped backup of the dataset."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dir_name = os.path.dirname(csv_path)
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    backup_path = os.path.join(dir_name, f"{base_name}_backup_{ts}.csv")
    shutil.copy2(csv_path, backup_path)
    return backup_path


def update_dataset(
    api_key: Optional[str] = None,
    csv_path: str = DEFAULT_CSV_PATH,
    pages: int = 50,
    min_votes: int = 150,
    start_year: Optional[int] = None,
    end_date: Optional[str] = None,
    sort_by: str = "vote_count.desc",
    workers: int = 8,
    update_existing: bool = False,
    dry_run: bool = False,
    no_backup: bool = False,
) -> Dict[str, Any]:
    """Run full pipeline: discover, fetch, normalize, pre-populate posters, and append to dataset."""
    # 1. Resolve API key
    key = (api_key or "").strip() or get_tmdb_api_key()
    if not key:
        raise ValueError(
            "TMDB API Key not found. Please provide --api-key or configure TMDB_API_KEY in .env, "
            ".streamlit/secrets.toml, or environment variables."
        )

    # 2. Inspect existing dataset
    df, existing_ids, max_release_date, max_index = get_dataset_info(csv_path)
    print(f"📊 Loaded existing dataset from {csv_path}: {len(df)} movies (Max Date: {max_release_date})")

    # 3. Determine date window
    if start_year:
        start_date = f"{start_year}-01-01"
    else:
        start_date = max_release_date or "2017-01-01"

    if not end_date:
        end_date = date.today().isoformat()

    # 4. Discover movies
    session = requests.Session()
    candidate_ids = discover_movie_ids(
        session=session,
        api_key=key,
        start_date=start_date,
        end_date=end_date,
        min_votes=min_votes,
        sort_by=sort_by,
        max_pages=pages,
    )

    # 5. Filter target IDs
    new_ids = [mid for mid in candidate_ids if mid not in existing_ids]
    existing_in_candidates = [mid for mid in candidate_ids if mid in existing_ids]

    print(f"  • New movies to fetch: {len(new_ids)}")
    if update_existing:
        print(f"  • Existing movies to refresh: {len(existing_in_candidates)}")
        ids_to_fetch = candidate_ids
    else:
        ids_to_fetch = new_ids

    if not ids_to_fetch:
        print("✅ No new movies to fetch. Dataset is already up-to-date!")
        return {
            "new_count": 0,
            "updated_count": 0,
            "total_movies": len(df),
            "backup_created": None,
        }

    # 6. Fetch details concurrently
    print(f"\n⚡ Fetching details & credits for {len(ids_to_fetch)} movies (workers={workers})...")
    fetched_details: List[Dict[str, Any]] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_id = {
            executor.submit(fetch_movie_detail, session, key, mid): mid
            for mid in ids_to_fetch
        }
        completed = 0
        total = len(future_to_id)
        for future in concurrent.futures.as_completed(future_to_id):
            completed += 1
            detail = future.result()
            if detail and isinstance(detail, dict) and "id" in detail:
                fetched_details.append(detail)
            if completed % 10 == 0 or completed == total:
                sys.stdout.write(f"\r  Progress: {completed}/{total} ({(completed/total)*100:.1f}%)")
                sys.stdout.flush()

    print(f"\n  Successfully fetched details for {len(fetched_details)} movies.")

    # 7. Pre-populate poster cache
    _load_disk_cache()
    cached_posters_count = 0
    for detail in fetched_details:
        mid_str = str(detail["id"])
        poster_path = detail.get("poster_path")
        if poster_path:
            poster_url = f"{TMDB_IMAGE_BASE}{poster_path}"
            _DISK_CACHE[mid_str] = poster_url
            cached_posters_count += 1

    if cached_posters_count > 0:
        _save_disk_cache()
        print(f"🖼️ Pre-populated poster cache with {cached_posters_count} poster URLs in {POSTER_CACHE_FILE}")

    # 8. Normalize records
    new_rows: List[Dict[str, Any]] = []
    current_index = max_index + 1
    updated_count = 0

    # Handle existing movie updates if enabled
    if update_existing and existing_in_candidates:
        fetched_dict = {d["id"]: d for d in fetched_details}
        for mid in existing_in_candidates:
            if mid in fetched_dict:
                d = fetched_dict[mid]
                mask = df["id"] == mid
                df.loc[mask, "vote_average"] = float(d.get("vote_average", 0.0) or 0.0)
                df.loc[mask, "vote_count"] = int(d.get("vote_count", 0) or 0)
                df.loc[mask, "popularity"] = float(d.get("popularity", 0.0) or 0.0)
                updated_count += 1

    # Prepare new movie rows
    for detail in fetched_details:
        if detail["id"] not in existing_ids:
            row = normalize_tmdb_movie(detail, current_index)
            new_rows.append(row)
            current_index += 1

    print(f"✨ Formatted {len(new_rows)} new movie records.")

    # 9. Dry-run check
    if dry_run:
        print(f"\n[DRY RUN] Would append {len(new_rows)} new movies and update {updated_count} existing movies.")
        print(f"[DRY RUN] Changes were NOT written to {csv_path}.")
        return {
            "new_count": len(new_rows),
            "updated_count": updated_count,
            "total_movies": len(df) + len(new_rows),
            "backup_created": None,
        }

    # 10. Backup original dataset
    backup_file = None
    if not no_backup and (new_rows or updated_count > 0):
        backup_file = create_backup(csv_path)
        print(f"💾 Created safety backup at: {backup_file}")

    # 11. Append and save updated dataset
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        # Ensure column ordering matches original
        cols = [c for c in EXPECTED_COLUMNS if c in df.columns]
        new_df = new_df[cols]
        updated_df = pd.concat([df, new_df], ignore_index=True)
    else:
        updated_df = df

    updated_df.to_csv(csv_path, index=False)
    print(f"🎉 Successfully updated {csv_path}!")
    print(f"  • Previous movies count: {len(df)}")
    print(f"  • New movies appended:   {len(new_rows)}")
    print(f"  • Existing refreshed:    {updated_count}")
    print(f"  • New total count:       {len(updated_df)}")

    return {
        "new_count": len(new_rows),
        "updated_count": updated_count,
        "total_movies": len(updated_df),
        "backup_created": backup_file,
    }


def main():
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="TMDB Dataset Updater: Fetch and sync recent popular movies into data/movies.csv"
    )
    parser.add_argument("--api-key", type=str, default="", help="TMDB API Key (or set in .env / secrets)")
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV_PATH, help="Path to movies.csv dataset")
    parser.add_argument("--pages", type=int, default=50, help="Number of TMDB discover pages (20/page, default: 50)")
    parser.add_argument("--min-votes", type=int, default=150, help="Minimum vote count threshold (default: 150)")
    parser.add_argument("--start-year", type=int, default=None, help="Start year (default: auto-detected from dataset)")
    parser.add_argument("--end-date", type=str, default=None, help="End date YYYY-MM-DD (default: today)")
    parser.add_argument("--sort-by", type=str, default="vote_count.desc", help="Sort order for discover API")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent workers for detail fetching (default: 8)")
    parser.add_argument("--update-existing", action="store_true", help="Refresh ratings for already existing movies")
    parser.add_argument("--dry-run", action="store_true", help="Simulate fetch without writing to CSV")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating safety backup file")

    args = parser.parse_args()

    try:
        update_dataset(
            api_key=args.api_key,
            csv_path=args.csv_path,
            pages=args.pages,
            min_votes=args.min_votes,
            start_year=args.start_year,
            end_date=args.end_date,
            sort_by=args.sort_by,
            workers=args.workers,
            update_existing=args.update_existing,
            dry_run=args.dry_run,
            no_backup=args.no_backup,
        )
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
