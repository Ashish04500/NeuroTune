"""Tests for the isolated SDD pilot feature extractor and metadata validator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.music_emotion.sdd_pilot import (
    DEFAULT_FEATURE_COLUMNS_PATH,
    aggregate_windows_to_song_features,
    extract_deam_compatible_windows,
    load_verified_ccby_metadata,
)
from ml.music_emotion.validation import DeamValidationError


def _write_synthetic_feature_columns(path: Path) -> list[str]:
    base_cols = [f"feat_{i}" for i in range(260)]
    cols_520 = [f"{c}_mean" for c in base_cols] + [f"{c}_std" for c in base_cols]
    path.write_text(json.dumps(cols_520), encoding="utf-8")
    return base_cols


def test_metadata_licence_rejection(tmp_path: Path) -> None:
    """Category A: Pure unit test verifying non-CC-BY licence rejection."""
    meta_dir = tmp_path / "sdd_meta"
    meta_dir.mkdir()
    pd.DataFrame(
        {
            "caption_id": [1],
            "track_id": [99],
            "caption": ["test"],
            "is_valid_subset": [True],
        }
    ).to_csv(meta_dir / "song_describer.csv", index=False)
    (meta_dir / "audio_licenses.txt").write_text(
        "99/99.mp3\nTrack by Artist from Jamendo: http://www.jamendo.com/track/99\n"
        "Available under a Creative Commons Attribution-Non-Commercial license: "
        "http://creativecommons.org/licenses/by-nc/3.0/\n--\n",
        encoding="utf-8",
    )
    with pytest.raises(DeamValidationError, match="CC BY"):
        load_verified_ccby_metadata([99], metadata_dir=meta_dir)


def test_aggregate_windows_to_song_features_with_synthetic_schema(tmp_path: Path) -> None:
    """Category A: Pure unit test verifying 260->520 window aggregation."""
    feat_path = tmp_path / "feature_columns.json"
    base_cols = _write_synthetic_feature_columns(feat_path)
    window_df = pd.DataFrame(np.ones((3, 260), dtype=np.float64), columns=base_cols)
    window_df.insert(0, "frameTime", [0.0, 0.5, 1.0])

    song_df = aggregate_windows_to_song_features(window_df, feature_columns_path=feat_path)
    assert song_df.shape == (1, 520)
    assert np.all(np.isfinite(song_df.to_numpy(dtype=np.float64)))


def test_decode_error_on_corrupt_audio(tmp_path: Path) -> None:
    """Category B: Optional-dependency test requiring audiofile + opensmile."""
    pytest.importorskip("audiofile")
    pytest.importorskip("opensmile")
    bad_audio = tmp_path / "corrupt.mp3"
    bad_audio.write_bytes(b"not-a-valid-mp3")
    with pytest.raises(RuntimeError, match="Failed to decode"):
        extract_deam_compatible_windows(bad_audio)


def test_synthetic_audio_extraction_and_520_aggregation(tmp_path: Path) -> None:
    """Category B+C: Requires soundfile, audiofile, opensmile, and feature_columns.json."""
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("audiofile")
    pytest.importorskip("opensmile")
    if not DEFAULT_FEATURE_COLUMNS_PATH.exists():
        pytest.skip("Offline model artifact feature_columns.json not present in workspace.")

    wav_path = tmp_path / "tone.wav"
    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(wav_path), sig, sr)

    window_df, meta = extract_deam_compatible_windows(wav_path)
    assert window_df.shape == (3, 261)
    assert meta["window_count"] == 3
    assert "frameTime" in window_df.columns

    song_df = aggregate_windows_to_song_features(window_df)
    assert song_df.shape == (1, 520)
    assert np.all(np.isfinite(song_df.to_numpy(dtype=np.float64)))
