"""Data Loader module for Movie Recommendation System."""

import os
import urllib.request
import pandas as pd

DATASET_URL = "https://raw.githubusercontent.com/rashida048/Some-NLP-Projects/master/movie_dataset.csv"
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DEFAULT_CSV_PATH = os.path.join(DEFAULT_DATA_DIR, "movies.csv")

SELECTED_FEATURES = ["genres", "keywords", "tagline", "cast", "director"]


def ensure_dataset(csv_path: str = DEFAULT_CSV_PATH, url: str = DATASET_URL) -> str:
    """Ensure that the movies dataset exists, downloading if necessary."""
    if not os.path.exists(csv_path):
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        print(f"Dataset not found at {csv_path}. Downloading from {url}...")
        urllib.request.urlretrieve(url, csv_path)
        print(f"Downloaded dataset successfully to {csv_path}.")
    return csv_path


def load_movies_data(csv_path: str = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Load and perform standard preprocessing matching the notebook pipeline."""
    ensure_dataset(csv_path)
    df = pd.read_csv(csv_path)

    # Ensure movie ID is present and deduplicate duplicate rows cleanly
    if "id" in df.columns:
        df["id"] = pd.to_numeric(df["id"], errors="coerce")
        df = df.dropna(subset=["id"]).copy()
        df["id"] = df["id"].astype(int)
        df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
        df["id"] = df.index

    # Keep positional index aligned 1-to-1 with row positions
    df["index"] = df.index

    # Fill nulls in selected features matching notebook cell 9
    for feature in SELECTED_FEATURES:
        if feature in df.columns:
            df[feature] = df[feature].fillna("").astype(str).replace("nan", "")
        else:
            df[feature] = ""

    # Ensure other display fields exist and are filled
    display_fields = ["title", "overview", "tagline", "release_date", "director", "cast", "genres"]
    for field in display_fields:
        if field in df.columns:
            df[field] = df[field].fillna("").astype(str).replace("nan", "")
        else:
            df[field] = ""

    # Ensure numeric columns are properly typed
    for num_col, as_int in [("vote_average", False), ("vote_count", True), ("popularity", False), ("runtime", False)]:
        if num_col in df.columns:
            series = pd.to_numeric(df[num_col], errors="coerce").fillna(0)
            df[num_col] = series.astype(int) if as_int else series.astype(float)
        else:
            df[num_col] = 0 if as_int else 0.0

    return df
