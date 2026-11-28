"""Data Loader module for Movie Recommendation System."""

import logging
import os
import shutil
import urllib.request
from typing import List, Tuple
import pandas as pd

logger = logging.getLogger(__name__)

DATASET_URL = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_CSV_PATH = os.path.join(DEFAULT_DATA_DIR, "movies.csv")

SELECTED_FEATURES: List[str] = ["genres", "keywords", "tagline", "cast", "director"]
DISPLAY_FIELDS: List[str] = ["title", "overview", "tagline", "release_date", "director", "cast", "genres"]
NUMERIC_FIELDS: List[Tuple[str, bool]] = [
    ("vote_average", False),
    ("vote_count", True),
    ("popularity", False),
    ("runtime", False),
]


def ensure_dataset(csv_path: str = DEFAULT_CSV_PATH, url: str = DATASET_URL, timeout: int = 30) -> str:
    """Ensure that the movies dataset exists locally, downloading it if missing.

    Downloads to a temporary file and atomically replaces the target path so a
    partial network failure cannot leave a corrupted CSV behind.

    Args:
        csv_path: Target path for the local ``movies.csv`` file.
        url: Fallback remote CSV URL if the local file does not exist.
        timeout: Network timeout in seconds when downloading the dataset.

    Returns:
        Resolved path to the local CSV dataset.
    """
    if os.path.exists(csv_path):
        return csv_path

    parent_dir = os.path.dirname(os.path.abspath(csv_path))
    os.makedirs(parent_dir, exist_ok=True)
    logger.info("Dataset not found at %s. Downloading from %s...", csv_path, url)

    temp_path = f"{csv_path}.download.tmp"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(temp_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file)
        os.replace(temp_path, csv_path)
        logger.info("Downloaded dataset successfully to %s.", csv_path)
    except Exception:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise

    return csv_path


def _sanitize_text_columns(df: pd.DataFrame, columns: List[str]) -> None:
    """Fill missing text columns in-place and normalize literal 'nan' strings."""
    for col in columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).replace("nan", "")
        else:
            df[col] = ""


def _sanitize_numeric_columns(df: pd.DataFrame, specs: List[Tuple[str, bool]]) -> None:
    """Coerce numeric columns in-place with safe default fallbacks."""
    for col, as_int in specs:
        if col in df.columns:
            series = pd.to_numeric(df[col], errors="coerce").fillna(0)
            df[col] = series.astype(int) if as_int else series.astype(float)
        else:
            df[col] = 0 if as_int else 0.0


def load_movies_data(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load and preprocess the movies dataset for content-based recommendation.

    Steps performed:
    1. Ensures ``csv_path`` exists (downloading the base dataset if absent).
    2. Deduplicates movie IDs and aligns the positional ``index`` column 1-to-1.
    3. Normalizes text feature/display fields and coerces numeric rating fields.

    Args:
        csv_path: Path to the movies CSV file.

    Returns:
        Cleaned ``pandas.DataFrame`` ready for TF-IDF vectorization and display.
    """
    ensure_dataset(csv_path)
    df = pd.read_csv(csv_path)

    # Ensure movie ID is present, numeric, and deduplicated
    if "id" in df.columns:
        df["id"] = pd.to_numeric(df["id"], errors="coerce")
        df = df.dropna(subset=["id"]).copy()
        df["id"] = df["id"].astype(int)
        df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        df["id"] = df.index

    # Keep positional index aligned 1-to-1 with row positions for similarity lookups
    df["index"] = df.index

    text_cols = list(dict.fromkeys(SELECTED_FEATURES + DISPLAY_FIELDS))
    _sanitize_text_columns(df, text_cols)
    _sanitize_numeric_columns(df, NUMERIC_FIELDS)

    return df
