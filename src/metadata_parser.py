"""Metadata parsing utilities for TMDB space-delimited and delimited strings."""

import re
from typing import List

_NAME_SUFFIXES = {"Jr.", "Jr", "Sr.", "Sr", "II", "III", "IV", "V"}
_SURNAME_PARTICLES = {
    "van", "von", "de", "del", "della", "da", "di", "du", "la", "le", "los", "las", "st.", "st",
    "Van", "Von", "De", "Del", "Della", "Da", "Di", "Du", "La", "Le", "Los", "Las", "St.", "St",
}
_MULTI_WORD_GENRES = ("Science Fiction", "TV Movie")
_EMPTY_MARKERS = {"nan", "n/a", "none", "null"}


def _clean_raw_string(value: object) -> str:
    """Return stripped string if meaningful, otherwise empty string."""
    if not value or not isinstance(value, str):
        return ""
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in _EMPTY_MARKERS:
        return ""
    return cleaned


def extract_actors(cast_str: str, max_actors: int = 5) -> List[str]:
    """Parse actor names from comma/pipe-delimited or space-separated TMDB cast strings.

    Handles generational suffixes (``Jr.``, ``Sr.``, ``II``, ``III``, ``IV``),
    middle initials (``Samuel L. Jackson``), and multi-part surname particles
    (``Jean-Claude Van Damme``, ``Benicio del Toro``).

    Args:
        cast_str: Raw cast string from the movies dataset.
        max_actors: Maximum number of actor names to return.

    Returns:
        Ordered list of parsed full actor names.
    """
    cleaned = _clean_raw_string(cast_str)
    if not cleaned or max_actors <= 0:
        return []

    # Structured delimiters take precedence when present
    if "," in cleaned or "|" in cleaned:
        parts = [p.strip() for p in re.split(r"[,|]+", cleaned) if p.strip()]
        return parts[:max_actors]

    # Reconstruct full names from space-separated TMDB cast strings
    tokens = cleaned.split()
    actors: List[str] = []
    i = 0
    n = len(tokens)

    while i < n and len(actors) < max_actors:
        name_parts = [tokens[i]]
        i += 1

        # Consume middle initials / surname particles before the surname
        while i < n:
            tok = tokens[i]
            is_initial = bool(re.match(r"^[A-Z]\.?$", tok))
            is_particle = tok in _SURNAME_PARTICLES
            name_parts.append(tok)
            i += 1
            if not (is_initial or is_particle):
                break

        # Consume trailing generational suffixes (Jr., Sr., II, III, IV)
        if i < n and tokens[i] in _NAME_SUFFIXES:
            name_parts.append(tokens[i])
            i += 1

        actors.append(" ".join(name_parts))

    return actors[:max_actors]


def extract_genres(genres_str: str) -> List[str]:
    """Parse genre names while preserving multi-word genres.

    Preserves ``Science Fiction`` and ``TV Movie`` when genres are stored as
    space-delimited TMDB strings, while also supporting comma- or pipe-delimited input.

    Args:
        genres_str: Raw genres string from the movies dataset.

    Returns:
        List of individual genre labels.
    """
    cleaned = _clean_raw_string(genres_str)
    if not cleaned:
        return []

    if "," in cleaned or "|" in cleaned:
        return [g.strip() for g in re.split(r"[,|]+", cleaned) if g.strip()]

    temp = cleaned
    for multi_word in _MULTI_WORD_GENRES:
        temp = re.sub(re.escape(multi_word), multi_word.replace(" ", "_"), temp, flags=re.IGNORECASE)

    return [g.replace("_", " ") for g in temp.split() if g.strip()]
