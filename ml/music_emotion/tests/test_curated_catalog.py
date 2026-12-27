"""Focused unit tests for the curated playable music catalog and audio path resolver."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ml.music_emotion.curated_catalog import (
    AUDIO_DIR_ENV_VAR,
    MUSIC_CATALOG_ENV_VAR,
    CuratedCatalogError,
    build_curated_catalog_from_sdd,
    load_curated_catalog,
    resolve_audio_dir,
    resolve_curated_catalog_with_audio,
    resolve_track_audio_path,
)


def _write_synthetic_sdd_sources(tmp_path: Path) -> tuple[Path, Path]:
    preds = pd.DataFrame(
        {
            "track_id": [20, 10],
            "title": ["Track Twenty", "Track Ten"],
            "artist": ["Artist B", "Artist A"],
            "license_url": [
                "http://creativecommons.org/licenses/by/3.0/",
                "http://creativecommons.org/licenses/by/2.5/se/",
            ],
            "source_url": [
                "http://www.jamendo.com/track/20",
                "http://www.jamendo.com/track/10",
            ],
            "duration_seconds": [120.0, 115.0],
            "extraction_status": ["success", "success"],
            "predicted_valence": [0.2, -0.3],
            "predicted_arousal": [-0.1, 0.4],
        }
    )
    # Deliberately reversed row order to verify track_id join rather than positional join
    manifest = pd.DataFrame(
        {
            "track_id": [10, 20],
            "title": ["Track Ten", "Track Twenty"],
            "artist": ["Artist A", "Artist B"],
            "license_name": [
                "Creative Commons Attribution license",
                "Creative Commons Attribution license",
            ],
            "license_url": [
                "http://creativecommons.org/licenses/by/2.5/se/",
                "http://creativecommons.org/licenses/by/3.0/",
            ],
            "source_url": [
                "http://www.jamendo.com/track/10",
                "http://www.jamendo.com/track/20",
            ],
            "zip_entry_path": ["audio/10/10.2min.mp3", "audio/20/20.2min.mp3"],
        }
    )
    preds_path = tmp_path / "preds.csv"
    man_path = tmp_path / "manifest.csv"
    preds.to_csv(preds_path, index=False)
    manifest.to_csv(man_path, index=False)
    return preds_path, man_path


def test_build_join_by_track_id_and_deterministic_load(tmp_path: Path) -> None:
    preds_path, man_path = _write_synthetic_sdd_sources(tmp_path)
    out_csv = tmp_path / "curated_music_catalog.csv"

    built = build_curated_catalog_from_sdd(
        predictions_path=preds_path,
        manifest_path=man_path,
        output_path=out_csv,
    )
    loaded1 = load_curated_catalog(out_csv)
    loaded2 = load_curated_catalog(out_csv)

    assert list(built["track_id"]) == [10, 20]
    assert loaded1.equals(loaded2)
    assert loaded1.loc[0, "audio_filename"] == "10.2min.mp3"
    assert "Creative Commons Attribution license" in loaded1.loc[0, "attribution_text"]


def test_catalog_validation_errors(tmp_path: Path) -> None:
    preds_path, man_path = _write_synthetic_sdd_sources(tmp_path)
    out_csv = tmp_path / "curated.csv"
    valid_df = build_curated_catalog_from_sdd(
        predictions_path=preds_path,
        manifest_path=man_path,
        output_path=out_csv,
    )

    # Missing required column
    bad_cols = valid_df.drop(columns=["license_url"])
    p_cols = tmp_path / "bad_cols.csv"
    bad_cols.to_csv(p_cols, index=False)
    with pytest.raises(CuratedCatalogError, match="missing required columns"):
        load_curated_catalog(p_cols)

    # Duplicate track_id
    dup_df = pd.concat([valid_df, valid_df.iloc[[0]]], ignore_index=True)
    p_dup = tmp_path / "dup.csv"
    dup_df.to_csv(p_dup, index=False)
    with pytest.raises(CuratedCatalogError, match="duplicate track_id"):
        load_curated_catalog(p_dup)

    # Invalid valence/arousal
    bad_val = valid_df.copy()
    bad_val.loc[0, "predicted_valence"] = 1.5
    p_val = tmp_path / "bad_val.csv"
    bad_val.to_csv(p_val, index=False)
    with pytest.raises(CuratedCatalogError, match="outside"):
        load_curated_catalog(p_val)

    # Missing / non-CC-BY licence
    bad_lic = valid_df.copy()
    bad_lic.loc[0, "license_url"] = "http://creativecommons.org/licenses/by-nc/3.0/"
    p_lic = tmp_path / "bad_lic.csv"
    bad_lic.to_csv(p_lic, index=False)
    with pytest.raises(CuratedCatalogError, match="Unsupported or non-CC-BY"):
        load_curated_catalog(p_lic)


def test_audio_dir_env_override_traversal_and_missing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preds_path, man_path = _write_synthetic_sdd_sources(tmp_path)
    out_csv = tmp_path / "curated.csv"
    build_curated_catalog_from_sdd(
        predictions_path=preds_path,
        manifest_path=man_path,
        output_path=out_csv,
    )

    # Missing audio directory configuration
    monkeypatch.delenv(AUDIO_DIR_ENV_VAR, raising=False)
    with pytest.raises(CuratedCatalogError, match=AUDIO_DIR_ENV_VAR):
        resolve_audio_dir()

    env_dir = tmp_path / "env_audio"
    explicit_dir = tmp_path / "explicit_audio"
    env_dir.mkdir()
    explicit_dir.mkdir()
    (env_dir / "10.2min.mp3").write_bytes(b"env-audio")
    (explicit_dir / "10.2min.mp3").write_bytes(b"explicit-audio")

    # Environment variable fallback
    monkeypatch.setenv(AUDIO_DIR_ENV_VAR, str(env_dir))
    assert resolve_track_audio_path("10.2min.mp3").parent == env_dir.resolve()

    # Explicit directory overrides env var
    assert (
        resolve_track_audio_path("10.2min.mp3", audio_dir=explicit_dir).parent
        == explicit_dir.resolve()
    )

    # Path traversal prevention
    for unsafe in ("../10.2min.mp3", "sub/10.2min.mp3", r"..\10.2min.mp3", "/etc/passwd"):
        with pytest.raises(CuratedCatalogError, match="Unsafe audio_filename"):
            resolve_track_audio_path(unsafe, audio_dir=explicit_dir)

    # Missing audio file handling (20.2min.mp3 absent)
    with pytest.raises(FileNotFoundError):
        resolve_track_audio_path("20.2min.mp3", audio_dir=explicit_dir)

    resolved_df = resolve_curated_catalog_with_audio(
        catalog_path=out_csv,
        audio_dir=explicit_dir,
        strict=False,
    )
    assert list(resolved_df["is_available"]) == [True, False]
    assert pd.notna(resolved_df.loc[0, "resolved_audio_path"])
    assert pd.isna(resolved_df.loc[1, "resolved_audio_path"])

    with pytest.raises(FileNotFoundError):
        resolve_curated_catalog_with_audio(
            catalog_path=out_csv,
            audio_dir=explicit_dir,
            strict=True,
        )


def test_catalog_path_env_override_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preds_path, man_path = _write_synthetic_sdd_sources(tmp_path)
    env_csv = tmp_path / "env catalog.csv"
    explicit_csv = tmp_path / "explicit_catalog.csv"

    env_df = build_curated_catalog_from_sdd(
        predictions_path=preds_path,
        manifest_path=man_path,
        output_path=env_csv,
    )
    explicit_df = env_df.iloc[[0]].copy()
    explicit_df.to_csv(explicit_csv, index=False)

    # 1. Environment variable override selects temporary catalogue
    monkeypatch.setenv(MUSIC_CATALOG_ENV_VAR, str(env_csv))
    loaded_env = load_curated_catalog()
    assert list(loaded_env["track_id"]) == [10, 20]

    # 2. Explicit argument takes precedence over environment variable
    loaded_explicit = load_curated_catalog(explicit_csv)
    assert list(loaded_explicit["track_id"]) == [10]

    # 3. Missing configured catalogue raises FileNotFoundError (no silent fallback)
    missing_csv = tmp_path / "does_not_exist.csv"
    monkeypatch.setenv(MUSIC_CATALOG_ENV_VAR, str(missing_csv))
    with pytest.raises(FileNotFoundError, match="Curated music catalog not found"):
        load_curated_catalog()
