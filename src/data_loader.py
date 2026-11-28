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

    # Ensure index column exists
    if "index" not in df.columns:
        df["index"] = df.index

    # Fill nulls in selected features matching notebook cell 9
    for feature in SELECTED_FEATURES:
        if feature in df.columns:
            df[feature] = df[feature].fillna("")
        else:
            df[feature] = ""

    # Ensure other display fields exist and are filled
    display_fields = ["title", "overview", "tagline", "release_date", "director", "cast", "genres"]
    for field in display_fields:
        if field in df.columns:
            df[field] = df[field].fillna("")
        else:
            df[field] = ""

    # Ensure numeric columns are properly typed
    if "vote_average" in df.columns:
        df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0.0)
    else:
        df["vote_average"] = 0.0

    if "vote_count" in df.columns:
        df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    else:
        df["vote_count"] = 0

    if "popularity" in df.columns:
        df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0.0)
    else:
        df["popularity"] = 0.0

    # Ensure movie ID is present
    if "id" not in df.columns:
        df["id"] = df["index"]

    return df
