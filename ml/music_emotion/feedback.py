"""Structured user feedback interface for DEAM music recommendations."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml.music_emotion.catalog import load_music_catalog
from ml.music_emotion.recommendation_config import MusicRecommendationConfig


def _validate_mood_value(value: Any, field_name: str) -> str | float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean.")
    if isinstance(value, (int, float)):
        val = float(value)
        if not math.isfinite(val) or val < -1.0 or val > 1.0:
            raise ValueError(
                f"Numeric {field_name} must be finite and in [-1.0, 1.0], got {value!r}."
            )
        return val
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} string cannot be empty.")
        return cleaned
    raise ValueError(
        f"{field_name} must be a non-empty string or numeric value in [-1.0, 1.0]."
    )


def validate_feedback_record(
    record: dict[str, Any],
    *,
    valid_song_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a single music recommendation feedback record."""
    if not isinstance(record, dict):
        raise ValueError("Feedback record must be a dictionary.")

    song_id = record.get("song_id")
    if isinstance(song_id, bool) or not isinstance(song_id, int):
        raise ValueError(f"song_id must be an integer, got {song_id!r}.")
    if valid_song_ids is not None and song_id not in valid_song_ids:
        raise ValueError(f"song_id {song_id} does not exist in the DEAM music catalogue.")

    liked = record.get("liked")
    if not isinstance(liked, bool):
        raise ValueError(f"liked must be a boolean, got {liked!r}.")

    mood_before = _validate_mood_value(
        record.get("perceived_mood_before"), "perceived_mood_before"
    )
    mood_after = _validate_mood_value(
        record.get("perceived_mood_after"), "perceived_mood_after"
    )

    session_rating = record.get("session_rating")
    if session_rating is not None:
        if (
            isinstance(session_rating, bool)
            or not isinstance(session_rating, int)
            or session_rating < 1
            or session_rating > 5
        ):
            raise ValueError(
                f"session_rating must be an integer in [1, 5] or None, got {session_rating!r}."
            )

    raw_ts = record.get("timestamp")
    if raw_ts is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    else:
        if not isinstance(raw_ts, str) or not raw_ts.strip():
            raise ValueError("timestamp must be a non-empty ISO-8601 string.")
        datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        timestamp = raw_ts.strip()

    return {
        "song_id": song_id,
        "liked": liked,
        "perceived_mood_before": mood_before,
        "perceived_mood_after": mood_after,
        "session_rating": session_rating,
        "timestamp": timestamp,
    }


def record_music_feedback(
    record: dict[str, Any],
    *,
    feedback_path: Path | None = None,
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Validate and append a feedback record to separate JSONL storage."""
    cfg = MusicRecommendationConfig()
    cat_df = load_music_catalog(catalog_path or cfg.catalog_path)
    valid_ids = set(cat_df["song_id"].astype(int).tolist())

    validated = validate_feedback_record(record, valid_song_ids=valid_ids)
    out_path = feedback_path or cfg.feedback_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(validated) + "\n")
    return validated


def load_music_feedback(feedback_path: Path | None = None) -> list[dict[str, Any]]:
    """Load stored feedback records from JSONL storage."""
    path = feedback_path or MusicRecommendationConfig().feedback_path
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records
