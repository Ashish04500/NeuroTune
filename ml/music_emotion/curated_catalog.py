"""Curated playable music catalog loader, validator, and audio path resolver."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SDD_PREDICTIONS_PATH = (
    PROJECT_ROOT / "ml" / "models" / "music_emotion" / "sdd_pilot" / "sdd_32_predictions.csv"
)
DEFAULT_SDD_MANIFEST_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "music_emotion"
    / "sdd_pilot"
    / "sdd_32_attribution_manifest.csv"
)
DEFAULT_CURATED_CATALOG_PATH = (
    PROJECT_ROOT / "ml" / "data" / "processed" / "curated_music" / "curated_music_catalog.csv"
)

AUDIO_DIR_ENV_VAR = "NEUROTUNE_AUDIO_DIR"
MUSIC_CATALOG_ENV_VAR = "NEUROTUNE_MUSIC_CATALOG_PATH"

REQUIRED_CURATED_COLUMNS: tuple[str, ...] = (
    "track_id",
    "title",
    "artist",
    "predicted_valence",
    "predicted_arousal",
    "license_name",
    "license_url",
    "source_url",
    "attribution_text",
    "duration_seconds",
    "audio_filename",
    "is_available",
)

CC_BY_URL_PATTERN = re.compile(r"^https?://creativecommons\.org/licenses/by/\d")


class CuratedCatalogError(ValueError):
    """Raised when curated music catalog data, licences, or audio config is invalid."""


def validate_cc_by_license(license_name: Any, license_url: Any) -> tuple[str, str]:
    """Validate that licence metadata explicitly specifies an approved CC BY licence."""
    if not isinstance(license_name, str) or not license_name.strip():
        raise CuratedCatalogError("Missing or empty license_name.")
    if not isinstance(license_url, str) or not license_url.strip():
        raise CuratedCatalogError("Missing or empty license_url.")

    clean_name = license_name.strip()
    clean_url = license_url.strip()
    if not CC_BY_URL_PATTERN.match(clean_url):
        raise CuratedCatalogError(
            f"Unsupported or non-CC-BY license_url {clean_url!r}; "
            "only verified CC BY licences without NC/SA/ND restrictions are permitted."
        )
    return clean_name, clean_url


def validate_safe_audio_filename(filename: Any) -> str:
    """Validate that audio_filename is a single-segment filename without traversal."""
    if not isinstance(filename, str) or not filename.strip():
        raise CuratedCatalogError("audio_filename must be a non-empty string.")
    cleaned = filename.strip()
    if (
        "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or PurePosixPath(cleaned).is_absolute()
        or PureWindowsPath(cleaned).is_absolute()
        or Path(cleaned).name != cleaned
    ):
        raise CuratedCatalogError(
            f"Unsafe audio_filename {filename!r}: path separators and traversal are forbidden."
        )
    return cleaned


def build_attribution_text(
    *,
    title: str,
    artist: str,
    license_name: str,
    license_url: str,
    source_url: str,
) -> str:
    """Format human-readable CC BY attribution text from verified metadata."""
    return f'"{title}" by {artist} — {license_name} ({license_url}) | Source: {source_url}'


def build_curated_catalog_from_sdd(
    *,
    predictions_path: Path = DEFAULT_SDD_PREDICTIONS_PATH,
    manifest_path: Path = DEFAULT_SDD_MANIFEST_PATH,
    output_path: Path = DEFAULT_CURATED_CATALOG_PATH,
) -> pd.DataFrame:
    """Join SDD predictions and attribution manifest by track_id into a curated catalog CSV."""
    for req in (predictions_path, manifest_path):
        if not req.exists():
            raise FileNotFoundError(f"Required SDD metadata file not found: {req}")

    preds_df = pd.read_csv(predictions_path)
    manifest_df = pd.read_csv(manifest_path)

    for label, df in (("predictions", preds_df), ("manifest", manifest_df)):
        if "track_id" not in df.columns:
            raise CuratedCatalogError(f"SDD {label} CSV missing 'track_id' column.")
        if df["track_id"].duplicated().any():
            raise CuratedCatalogError(f"SDD {label} CSV contains duplicate track_id values.")

    if set(preds_df["track_id"].tolist()) != set(manifest_df["track_id"].tolist()):
        raise CuratedCatalogError("Mismatch between prediction and manifest track_id sets.")

    joined = pd.merge(
        preds_df,
        manifest_df,
        on="track_id",
        how="inner",
        validate="one_to_one",
        suffixes=("_pred", "_manifest"),
    )

    rows: list[dict[str, Any]] = []
    for _, rec in joined.iterrows():
        if str(rec.get("extraction_status", "")).strip() != "success":
            raise CuratedCatalogError(
                f"Track {rec['track_id']} does not have extraction_status='success'."
            )

        lic_url_pred = str(rec.get("license_url_pred", "")).strip()
        lic_url_man = str(rec.get("license_url_manifest", "")).strip()
        if lic_url_pred != lic_url_man:
            raise CuratedCatalogError(
                f"License URL mismatch for track {rec['track_id']}: {lic_url_pred!r} != {lic_url_man!r}"
            )

        lic_name, lic_url = validate_cc_by_license(rec.get("license_name"), lic_url_man)
        title = str(rec.get("title_manifest") or rec.get("title_pred") or "").strip()
        artist = str(rec.get("artist_manifest") or rec.get("artist_pred") or "").strip()
        source_url = str(rec.get("source_url_manifest") or rec.get("source_url_pred") or "").strip()
        audio_filename = validate_safe_audio_filename(Path(str(rec["zip_entry_path"])).name)

        if not title or not artist or not source_url:
            raise CuratedCatalogError(f"Track {rec['track_id']} is missing title, artist, or source_url.")

        rows.append(
            {
                "track_id": int(rec["track_id"]),
                "title": title,
                "artist": artist,
                "predicted_valence": float(rec["predicted_valence"]),
                "predicted_arousal": float(rec["predicted_arousal"]),
                "license_name": lic_name,
                "license_url": lic_url,
                "source_url": source_url,
                "attribution_text": build_attribution_text(
                    title=title,
                    artist=artist,
                    license_name=lic_name,
                    license_url=lic_url,
                    source_url=source_url,
                ),
                "duration_seconds": float(rec["duration_seconds"]),
                "audio_filename": audio_filename,
                "is_available": True,
            }
        )

    catalog_df = pd.DataFrame(rows, columns=list(REQUIRED_CURATED_COLUMNS))
    validated_df = validate_curated_catalog_df(catalog_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(output_path, index=False)
    return validated_df


def validate_curated_catalog_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, uniqueness, emotion bounds, licences, and safe filenames."""
    missing_cols = [c for c in REQUIRED_CURATED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise CuratedCatalogError(f"Curated catalog missing required columns: {missing_cols}")

    if df.empty:
        raise CuratedCatalogError("Curated catalog is empty.")

    out = df.copy()
    if out["track_id"].isna().any():
        raise CuratedCatalogError("Curated catalog contains missing track_id values.")
    tid_num = pd.to_numeric(out["track_id"], errors="coerce")
    if tid_num.isna().any() or not np.all(np.isfinite(tid_num)) or not np.all(tid_num % 1 == 0):
        raise CuratedCatalogError("Curated catalog contains non-integer track_id values.")
    out["track_id"] = tid_num.astype(np.int64)

    if out["track_id"].duplicated().any():
        dups = sorted(out.loc[out["track_id"].duplicated(), "track_id"].unique().tolist())
        raise CuratedCatalogError(f"Curated catalog contains duplicate track_id(s): {dups}")

    for coord in ("predicted_valence", "predicted_arousal"):
        vals = pd.to_numeric(out[coord], errors="coerce")
        if vals.isna().any() or not np.all(np.isfinite(vals)):
            raise CuratedCatalogError(f"Column '{coord}' contains missing or non-finite values.")
        if ((vals < -1.0) | (vals > 1.0)).any():
            raise CuratedCatalogError(f"Column '{coord}' contains values outside [-1.0, 1.0].")
        out[coord] = vals.astype(np.float64)

    dur = pd.to_numeric(out["duration_seconds"], errors="coerce")
    if dur.isna().any() or not np.all(np.isfinite(dur)) or (dur <= 0.0).any():
        raise CuratedCatalogError("duration_seconds must be finite and positive.")
    out["duration_seconds"] = dur.astype(np.float64)

    for text_col in ("title", "artist", "source_url", "attribution_text"):
        if out[text_col].isna().any() or (out[text_col].astype(str).str.strip() == "").any():
            raise CuratedCatalogError(f"Column '{text_col}' contains missing or empty values.")
        out[text_col] = out[text_col].astype(str).str.strip()

    for idx, row in out.iterrows():
        lic_name, lic_url = validate_cc_by_license(row["license_name"], row["license_url"])
        safe_name = validate_safe_audio_filename(row["audio_filename"])
        out.at[idx, "license_name"] = lic_name
        out.at[idx, "license_url"] = lic_url
        out.at[idx, "audio_filename"] = safe_name

    out["is_available"] = out["is_available"].astype(bool)
    return out.sort_values("track_id", kind="mergesort").reset_index(drop=True)


def load_curated_catalog(
    catalog_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load and validate the curated playable music catalog CSV."""
    if catalog_path is not None:
        path = Path(catalog_path)
    else:
        env_val = os.environ.get(MUSIC_CATALOG_ENV_VAR)
        path = (
            Path(env_val.strip()).expanduser()
            if env_val and env_val.strip()
            else DEFAULT_CURATED_CATALOG_PATH
        )
    if not path.exists():
        raise FileNotFoundError(f"Curated music catalog not found: {path}")
    df = pd.read_csv(path)
    return validate_curated_catalog_df(df)


def resolve_audio_dir(audio_dir: Path | str | None = None) -> Path:
    """Resolve and validate the external audio directory from argument or NEUROTUNE_AUDIO_DIR."""
    if audio_dir is not None:
        raw = str(audio_dir).strip()
        if not raw:
            raise CuratedCatalogError("Explicit audio_dir cannot be empty.")
        resolved = Path(raw).expanduser().resolve()
    else:
        env_val = os.environ.get(AUDIO_DIR_ENV_VAR)
        if env_val is None or not env_val.strip():
            raise CuratedCatalogError(
                f"{AUDIO_DIR_ENV_VAR} is not configured and no explicit audio_dir was provided."
            )
        resolved = Path(env_val.strip()).expanduser().resolve()

    if not resolved.exists() or not resolved.is_dir():
        raise CuratedCatalogError(
            f"Configured audio directory does not exist or is not a directory: {resolved}"
        )
    return resolved


def resolve_track_audio_path(
    audio_filename: str,
    *,
    audio_dir: Path | str | None = None,
) -> Path:
    """Safely resolve a track's audio filename within the configured audio directory."""
    safe_name = validate_safe_audio_filename(audio_filename)
    base_dir = resolve_audio_dir(audio_dir)
    candidate = (base_dir / safe_name).resolve()

    if not candidate.is_relative_to(base_dir):
        raise CuratedCatalogError(
            f"Path traversal blocked for audio_filename={audio_filename!r}."
        )
    if not candidate.exists() or not candidate.is_file():
        raise FileNotFoundError(f"Audio file not found in '{base_dir}': {safe_name}")
    return candidate


def resolve_curated_catalog_with_audio(
    *,
    catalog_path: Path | str | None = None,
    audio_dir: Path | str | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """Load curated catalog and resolve local audio availability without modifying files."""
    df = load_curated_catalog(catalog_path)
    base_dir = resolve_audio_dir(audio_dir)

    resolved_paths: list[str | None] = []
    availabilities: list[bool] = []
    for filename in df["audio_filename"].tolist():
        try:
            path = resolve_track_audio_path(filename, audio_dir=base_dir)
            resolved_paths.append(str(path))
            availabilities.append(True)
        except FileNotFoundError:
            if strict:
                raise
            resolved_paths.append(None)
            availabilities.append(False)

    df["resolved_audio_path"] = resolved_paths
    df["is_available"] = availabilities
    return df


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build or validate NeuroTune curated music catalog.")
    parser.add_argument("--build", action="store_true", help="Build curated_music_catalog.csv from SDD files.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.build:
        df = build_curated_catalog_from_sdd()
        print(f"Built curated catalog with {len(df)} tracks at {DEFAULT_CURATED_CATALOG_PATH}")
        return 0
    _build_arg_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
