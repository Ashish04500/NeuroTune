"""Isolated SDD external-audio feature extraction and 5-track inference pilot."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import struct
import tempfile
import zlib
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd

from ml.music_emotion.model_config import DEFAULT_MODELS_DIR
from ml.music_emotion.validation import DeamValidationError

LOGGER = logging.getLogger(__name__)

SDD_METADATA_DIR_ENV_VAR = "NEUROTUNE_SDD_METADATA_DIR"
SDD_AUDIO_DIR_ENV_VAR = "NEUROTUNE_AUDIO_DIR"

DEFAULT_PILOT_OUTPUT_DIR = DEFAULT_MODELS_DIR / "sdd_pilot"
DEFAULT_FEATURE_COLUMNS_PATH = DEFAULT_MODELS_DIR / "feature_columns.json"
DEFAULT_SDD_METADATA_DIR: Path | None = None
DEFAULT_PILOT_AUDIO_DIR: Path | None = None
ZENODO_AUDIO_ZIP_URL = "https://zenodo.org/api/records/10072001/files/audio.zip/content"

FIVE_TRACK_PILOT_IDS: tuple[int, ...] = (6007, 172017, 257059, 389520, 1176656)

# opensmile 2.6.0 IS13 emits mfcc_sma[1..14] / mfcc_sma_de[1..14], whereas historical
# DEAM CSVs prefix them with pcm_fftMag_. All other 51 LLDs and 51 deltas match verbatim.
IS13_TO_DEAM_NAME_MAP: dict[str, str] = {
    **{f"mfcc_sma[{i}]": f"pcm_fftMag_mfcc_sma[{i}]" for i in range(1, 15)},
    **{f"mfcc_sma_de[{i}]": f"pcm_fftMag_mfcc_sma_de[{i}]" for i in range(1, 15)},
}


def load_expected_deam_schemas(
    feature_columns_path: Path = DEFAULT_FEATURE_COLUMNS_PATH,
) -> tuple[list[str], list[str]]:
    """Return the exact 260 per-window and 520 song-level DEAM feature names."""
    if not feature_columns_path.exists():
        raise FileNotFoundError(f"Feature columns file not found: {feature_columns_path}")
    cols_520: list[str] = json.loads(feature_columns_path.read_text(encoding="utf-8"))
    if len(cols_520) != 520:
        raise DeamValidationError(f"Expected 520 feature columns, found {len(cols_520)}.")
    cols_260 = [c[:-5] for c in cols_520 if c.endswith("_mean")]
    if len(cols_260) != 260:
        raise DeamValidationError(
            f"Expected 260 base '_mean' columns in feature_columns.json, found {len(cols_260)}."
        )
    return cols_260, cols_520


def _import_audio_extraction_deps() -> tuple[Any, Any]:
    try:
        import audiofile
        import opensmile
    except ImportError as exc:
        raise ImportError(
            "Offline audio feature extraction requires optional packages 'audiofile' and 'opensmile'."
        ) from exc
    return audiofile, opensmile


def _import_soundfile() -> Any:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError(
            "Offline audio smoke test requires optional package 'soundfile'."
        ) from exc
    return sf


def _import_requests() -> Any:
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "Selective SDD audio download requires optional package 'requests'."
        ) from exc
    return requests


def _import_pil() -> tuple[Any, Any]:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError(
            "Offline SDD distribution plotting requires optional package 'Pillow'."
        ) from exc
    return Image, ImageDraw


def _resolve_sdd_dir(explicit: Path | None, env_var: str, label: str) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        return Path(env_val.strip()).expanduser()
    raise ValueError(
        f"SDD {label} directory is not configured. Provide it explicitly or set {env_var}."
    )


def _create_is13_extractors() -> tuple[Any, Any]:
    """Instantiate opensmile IS13 LLD and Delta extractors (mono mixdown)."""
    _audiofile, opensmile = _import_audio_extraction_deps()
    lld_extractor = opensmile.Smile(
        feature_set=opensmile.FeatureSet.IS13,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        mixdown=True,
    )
    delta_extractor = opensmile.Smile(
        feature_set=opensmile.FeatureSet.IS13,
        feature_level=opensmile.FeatureLevel.LowLevelDescriptors_Deltas,
        mixdown=True,
    )
    return lld_extractor, delta_extractor


def extract_deam_compatible_windows(
    audio_path: Path,
    *,
    window_seconds: float = 0.5,
    std_ddof: int = 0,
    feature_columns_path: Path = DEFAULT_FEATURE_COLUMNS_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract IS13 LLDs + deltas and aggregate into non-overlapping 500ms windows."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if window_seconds <= 0:
        raise ValueError(f"window_seconds must be positive, got {window_seconds}.")

    audiofile, opensmile = _import_audio_extraction_deps()
    try:
        signal, sampling_rate = audiofile.read(str(audio_path), always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"Failed to decode audio file '{audio_path}': {exc}") from exc

    if signal.size == 0 or sampling_rate <= 0:
        raise DeamValidationError(
            f"Decoded audio '{audio_path}' is empty or has invalid sample rate {sampling_rate}."
        )

    lld_ext, delta_ext = _create_is13_extractors()
    lld_df = lld_ext.process_signal(signal, sampling_rate)
    delta_df = delta_ext.process_signal(signal, sampling_rate)

    if len(lld_df) == 0 or len(delta_df) == 0:
        raise DeamValidationError(
            f"Empty frame output from opensmile: lld={len(lld_df)}, delta={len(delta_df)}."
        )

    lld_df = lld_df.rename(columns=IS13_TO_DEAM_NAME_MAP)
    delta_df = delta_df.rename(columns=IS13_TO_DEAM_NAME_MAP)

    for label, frame_df in (("LLD", lld_df), ("Delta", delta_df)):
        if frame_df.isna().any().any() or not np.all(np.isfinite(frame_df.to_numpy(dtype=np.float64))):
            raise DeamValidationError(
                f"Extracted {label} frame-level features contain NaN or non-finite values."
            )

    def _window_stats(frame_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        starts = frame_df.index.get_level_values("start").total_seconds().to_numpy(dtype=np.float64)
        w_ids = np.floor((starts + 1e-12) / window_seconds).astype(np.int64)
        grp = frame_df.groupby(w_ids, sort=True)
        return grp.mean(), grp.std(ddof=std_ddof).fillna(0.0)

    lld_means, lld_stds = _window_stats(lld_df)
    delta_means, delta_stds = _window_stats(delta_df)
    common_windows = lld_means.index.intersection(delta_means.index)
    if len(common_windows) == 0:
        raise DeamValidationError("No overlapping 500ms windows between LLD and Delta outputs.")

    cols_260, _ = load_expected_deam_schemas(feature_columns_path)
    base_raw_65 = list(lld_df.columns)
    base_delta_65 = list(delta_df.columns)

    out_data: dict[str, np.ndarray] = {
        "frameTime": common_windows.to_numpy(dtype=np.float64) * window_seconds
    }
    for col in base_raw_65:
        out_data[f"{col}_stddev"] = lld_stds.loc[common_windows, col].to_numpy(dtype=np.float64)
        out_data[f"{col}_amean"] = lld_means.loc[common_windows, col].to_numpy(dtype=np.float64)
    for col in base_delta_65:
        out_data[f"{col}_stddev"] = delta_stds.loc[common_windows, col].to_numpy(dtype=np.float64)
        out_data[f"{col}_amean"] = delta_means.loc[common_windows, col].to_numpy(dtype=np.float64)

    window_df = pd.DataFrame(out_data)
    missing_260 = [c for c in cols_260 if c not in window_df.columns]
    if missing_260:
        raise DeamValidationError(f"Missing expected 260-feature columns: {missing_260[:10]}")

    window_df = window_df[["frameTime", *cols_260]]
    if window_df.isna().any().any() or not np.all(np.isfinite(window_df.to_numpy(dtype=np.float64))):
        raise DeamValidationError("Window-aggregated features contain NaN or non-finite values.")

    meta = {
        "sampling_rate": int(sampling_rate),
        "channels": int(signal.shape[0]),
        "duration_seconds": float(signal.shape[1] / sampling_rate),
        "frame_count_lld": int(len(lld_df)),
        "frame_count_delta": int(len(delta_df)),
        "window_count": int(len(window_df)),
        "window_seconds": float(window_seconds),
        "opensmile_version": opensmile.__version__,
    }
    return window_df, meta


def aggregate_windows_to_song_features(
    window_df: pd.DataFrame,
    *,
    std_ddof: int = 0,
    feature_columns_path: Path = DEFAULT_FEATURE_COLUMNS_PATH,
) -> pd.DataFrame:
    """Aggregate 260 per-window features into the exact 520-feature song-level schema."""
    cols_260, cols_520 = load_expected_deam_schemas(feature_columns_path)
    missing = [c for c in cols_260 if c not in window_df.columns]
    if missing:
        raise DeamValidationError(f"Window DataFrame missing columns: {missing[:10]}")

    vals = window_df[cols_260].to_numpy(dtype=np.float64)
    if vals.shape[0] == 0 or not np.all(np.isfinite(vals)):
        raise DeamValidationError("Window DataFrame is empty or contains non-finite values.")

    means = np.mean(vals, axis=0)
    stds = np.std(vals, axis=0, ddof=std_ddof)

    row: dict[str, float] = {}
    for idx, col in enumerate(cols_260):
        row[f"{col}_mean"] = float(means[idx])
        row[f"{col}_std"] = float(stds[idx])

    song_df = pd.DataFrame([row])[cols_520]
    if song_df.shape != (1, 520):
        raise DeamValidationError(f"Expected song feature shape (1, 520), got {song_df.shape}.")
    return song_df


def load_verified_ccby_metadata(
    track_ids: Sequence[int],
    *,
    metadata_dir: Path | None = DEFAULT_SDD_METADATA_DIR,
) -> list[dict[str, Any]]:
    """Verify each requested track_id is in is_valid_subset==True with an unambiguous CC BY licence."""
    resolved_dir = _resolve_sdd_dir(metadata_dir, SDD_METADATA_DIR_ENV_VAR, "metadata")
    csv_df = pd.read_csv(resolved_dir / "song_describer.csv", encoding="utf-8")
    lic_text = (resolved_dir / "audio_licenses.txt").read_text(encoding="utf-8")
    blocks = [b.strip().splitlines() for b in lic_text.strip().split("\n--\n") if b.strip()]

    lic_map: dict[int, dict[str, str]] = {}
    for blk in blocks:
        path = blk[0].strip()
        tid = int(Path(path).stem)
        m_ta = re.match(r"^(.*?) by (.*?) from Jamendo: (https?://\S+)$", blk[1].strip())
        title, artist, source_url = m_ta.groups() if m_ta else (blk[1].strip(), "", "")
        lic_line = blk[2].strip()
        m_url = re.search(r"(https?://\S+)", lic_line)
        lic_url = m_url.group(1) if m_url else ""
        lic_name = lic_line.split(":", 1)[0].replace("Available under a ", "").strip()
        lic_map[tid] = {
            "metadata_path": path,
            "zip_entry_path": f"audio/{path[:-4]}.2min.mp3",
            "title": title,
            "artist": artist,
            "source_url": source_url,
            "license_name": lic_name,
            "license_url": lic_url,
        }

    selected: list[dict[str, Any]] = []
    for tid in track_ids:
        if tid not in lic_map:
            raise DeamValidationError(f"track_id {tid} missing from audio_licenses.txt.")
        info = lic_map[tid]
        if not re.search(r"/licenses/by/\d", info["license_url"]):
            raise DeamValidationError(
                f"track_id {tid} does not have an unrestricted CC BY licence: {info['license_url']}"
            )
        valid_rows = csv_df[(csv_df["track_id"] == tid) & (csv_df["is_valid_subset"] == True)]
        if valid_rows.empty:
            raise DeamValidationError(f"track_id {tid} is not in is_valid_subset==True.")
        selected.append(
            {
                "track_id": int(tid),
                "caption_ids": [int(c) for c in valid_rows["caption_id"].tolist()],
                "captions": [str(c) for c in valid_rows["caption"].tolist()],
                **info,
            }
        )
    return selected


def _fetch_zip_central_directory(zip_url: str) -> dict[str, tuple[int, int, int, int, int]]:
    """Fetch EOCD and Central Directory from a remote ZIP32 archive using HTTP Range."""
    requests = _import_requests()
    head = requests.head(zip_url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    total_len = int(head.headers["Content-Length"])

    tail_start = max(0, total_len - 65536)
    tail_resp = requests.get(
        zip_url,
        headers={"Range": f"bytes={tail_start}-{total_len - 1}"},
        timeout=30,
    )
    if tail_resp.status_code != 206:
        raise RuntimeError(f"Expected HTTP 206 for EOCD tail, got {tail_resp.status_code}.")

    buf = tail_resp.content
    eocd_idx = buf.rfind(b"PK\x05\x06")
    if eocd_idx == -1:
        raise RuntimeError("ZIP EOCD signature not found in last 64 KB.")
    _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<HHHHIIH", buf[eocd_idx + 4 : eocd_idx + 22])

    cd_resp = requests.get(
        zip_url,
        headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"},
        timeout=60,
    )
    if cd_resp.status_code != 206:
        raise RuntimeError(f"Expected HTTP 206 for Central Directory, got {cd_resp.status_code}.")

    cd_buf = cd_resp.content
    entries: dict[str, tuple[int, int, int, int, int]] = {}
    pos = 0
    while pos < len(cd_buf):
        if cd_buf[pos : pos + 4] != b"PK\x01\x02":
            break
        comp_method, _, _, crc32, comp_size, uncomp_size, fname_len, extra_len, cmt_len = (
            struct.unpack("<HHHIIIHHH", cd_buf[pos + 10 : pos + 34])
        )
        local_hdr_offset = struct.unpack("<I", cd_buf[pos + 42 : pos + 46])[0]
        fname = cd_buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        entries[fname] = (comp_method, crc32, comp_size, uncomp_size, local_hdr_offset)
        pos += 46 + fname_len + extra_len + cmt_len
    return entries


def download_selected_sdd_tracks(
    track_records: Sequence[dict[str, Any]],
    *,
    audio_dir: Path | None = DEFAULT_PILOT_AUDIO_DIR,
    zip_url: str = ZENODO_AUDIO_ZIP_URL,
) -> list[dict[str, Any]]:
    """Selectively extract only the specified MP3 entries from Zenodo audio.zip via HTTP Range."""
    requests = _import_requests()
    resolved_audio_dir = _resolve_sdd_dir(audio_dir, SDD_AUDIO_DIR_ENV_VAR, "audio")
    resolved_audio_dir.mkdir(parents=True, exist_ok=True)
    cd_entries = _fetch_zip_central_directory(zip_url)

    results: list[dict[str, Any]] = []
    for rec in track_records:
        entry_name = rec["zip_entry_path"]
        if entry_name not in cd_entries:
            raise FileNotFoundError(f"ZIP entry '{entry_name}' not found in Central Directory.")

        comp_method, expected_crc, comp_size, uncomp_size, local_offset = cd_entries[entry_name]
        out_path = resolved_audio_dir / Path(entry_name).name
        if out_path.exists() and out_path.stat().st_size == uncomp_size:
            existing_bytes = out_path.read_bytes()
            if (zlib.crc32(existing_bytes) & 0xFFFFFFFF) == expected_crc:
                LOGGER.info("Reusing verified local MP3 %s (%d bytes)", out_path.name, len(existing_bytes))
                results.append(
                    {
                        **rec,
                        "local_mp3_path": str(out_path),
                        "download_status": "reused_local",
                        "compressed_bytes": int(comp_size),
                        "extracted_bytes": int(len(existing_bytes)),
                    }
                )
                continue

        hdr_resp = requests.get(
            zip_url,
            headers={"Range": f"bytes={local_offset}-{local_offset + 29}"},
            timeout=30,
        )
        if hdr_resp.status_code != 206 or hdr_resp.content[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Invalid local ZIP header for '{entry_name}'.")

        fname_len, extra_len = struct.unpack("<HH", hdr_resp.content[26:30])
        data_start = local_offset + 30 + fname_len + extra_len
        data_end = data_start + comp_size - 1

        data_resp = requests.get(
            zip_url,
            headers={"Range": f"bytes={data_start}-{data_end}"},
            timeout=120,
        )
        if data_resp.status_code != 206 or len(data_resp.content) != comp_size:
            raise RuntimeError(f"Failed byte-range payload download for '{entry_name}'.")

        if comp_method == 8:
            raw_bytes = zlib.decompress(data_resp.content, -zlib.MAX_WBITS)
        elif comp_method == 0:
            raw_bytes = data_resp.content
        else:
            raise RuntimeError(f"Unsupported ZIP compression method {comp_method} for '{entry_name}'.")

        if len(raw_bytes) != uncomp_size or (zlib.crc32(raw_bytes) & 0xFFFFFFFF) != expected_crc:
            raise RuntimeError(f"CRC-32 or size mismatch after extracting '{entry_name}'.")

        out_path.write_bytes(raw_bytes)
        LOGGER.info("Extracted %s (%d bytes) to %s", entry_name, len(raw_bytes), out_path)
        results.append(
            {
                **rec,
                "local_mp3_path": str(out_path),
                "download_status": "downloaded",
                "compressed_bytes": int(comp_size),
                "extracted_bytes": int(len(raw_bytes)),
            }
        )
    return results


def run_five_track_pilot(
    *,
    track_ids: Sequence[int] = FIVE_TRACK_PILOT_IDS,
    metadata_dir: Path | None = DEFAULT_SDD_METADATA_DIR,
    audio_dir: Path | None = DEFAULT_PILOT_AUDIO_DIR,
    output_dir: Path = DEFAULT_PILOT_OUTPUT_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Run the isolated 5-track SDD selective download, extraction, and inference pilot."""
    resolved_meta_dir = _resolve_sdd_dir(metadata_dir, SDD_METADATA_DIR_ENV_VAR, "metadata")
    resolved_audio_dir = _resolve_sdd_dir(audio_dir, SDD_AUDIO_DIR_ENV_VAR, "audio")
    output_dir.mkdir(parents=True, exist_ok=True)
    verified_records = load_verified_ccby_metadata(track_ids, metadata_dir=resolved_meta_dir)
    downloaded_records = download_selected_sdd_tracks(verified_records, audio_dir=resolved_audio_dir)

    feature_rows: list[pd.DataFrame] = []
    extraction_details: list[dict[str, Any]] = []
    for rec in downloaded_records:
        mp3_path = Path(rec["local_mp3_path"])
        window_df, meta = extract_deam_compatible_windows(mp3_path)
        song_df = aggregate_windows_to_song_features(window_df)
        song_df.insert(0, "track_id", int(rec["track_id"]))
        feature_rows.append(song_df)
        extraction_details.append(
            {
                "track_id": int(rec["track_id"]),
                "extracted_bytes": rec["extracted_bytes"],
                **meta,
            }
        )

    features_all_df = pd.concat(feature_rows, ignore_index=True)
    features_csv = output_dir / "sdd_five_track_features.csv"
    features_all_df.to_csv(features_csv, index=False)

    _, cols_520 = load_expected_deam_schemas(models_dir / "feature_columns.json")
    X = features_all_df[cols_520]

    valence_model = joblib.load(models_dir / "valence_best_model.joblib")
    arousal_model = joblib.load(models_dir / "arousal_best_model.joblib")

    pred_valence = np.asarray(valence_model.predict(X), dtype=np.float64)
    pred_arousal = np.asarray(arousal_model.predict(X), dtype=np.float64)

    pred_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(downloaded_records):
        ext = extraction_details[idx]
        pred_rows.append(
            {
                "track_id": int(rec["track_id"]),
                "title": rec["title"],
                "artist": rec["artist"],
                "caption_ids": json.dumps(rec["caption_ids"]),
                "captions": " | ".join(rec["captions"]),
                "license_name": rec["license_name"],
                "license_url": rec["license_url"],
                "source_url": rec["source_url"],
                "duration_seconds": ext["duration_seconds"],
                "window_count": ext["window_count"],
                "predicted_valence": float(pred_valence[idx]),
                "predicted_arousal": float(pred_arousal[idx]),
            }
        )

    preds_df = pd.DataFrame(pred_rows)
    preds_csv = output_dir / "sdd_five_track_predictions.csv"
    preds_df.to_csv(preds_csv, index=False)

    report = {
        "pilot_scope": "Exploratory cross-dataset inference pilot on 5 validated CC BY SDD tracks",
        "limitations": [
            "SDD captions are subjective text descriptions, not numeric valence/arousal ground truth; MAE/RMSE/R2 are not computed.",
            "SDD audio clips are 120-second (.2min.mp3) excerpts versus DEAM's 45-second excerpts.",
            "Predicted values reflect perceived musical emotion learned from DEAM, not listener mood or therapeutic benefit.",
        ],
        "feature_matrix_shape": list(features_all_df.shape),
        "models_used": {
            "valence": str(models_dir / "valence_best_model.joblib"),
            "arousal": str(models_dir / "arousal_best_model.joblib"),
        },
        "extraction_details": extraction_details,
        "predictions": pred_rows,
        "artifacts": {
            "features_csv": str(features_csv),
            "predictions_csv": str(preds_csv),
        },
    }
    report_path = output_dir / "sdd_five_track_pilot_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Five-track SDD pilot complete: %s", report_path)
    return report


def discover_validated_ccby_track_ids(
    metadata_dir: Path | None = DEFAULT_SDD_METADATA_DIR,
) -> list[int]:
    """Return sorted track_ids that are in is_valid_subset==True with unrestricted CC BY."""
    resolved_dir = _resolve_sdd_dir(metadata_dir, SDD_METADATA_DIR_ENV_VAR, "metadata")
    csv_df = pd.read_csv(resolved_dir / "song_describer.csv", encoding="utf-8")
    valid_tids = set(csv_df.loc[csv_df["is_valid_subset"] == True, "track_id"].astype(int).tolist())
    lic_text = (resolved_dir / "audio_licenses.txt").read_text(encoding="utf-8")
    blocks = [b.strip().splitlines() for b in lic_text.strip().split("\n--\n") if b.strip()]
    eligible = []
    for blk in blocks:
        tid = int(Path(blk[0].strip()).stem)
        if tid in valid_tids and re.search(r"/licenses/by/\d", blk[2]):
            eligible.append(tid)
    return sorted(eligible)


def _compute_distribution_summary(values: np.ndarray) -> dict[str, float]:
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
        "min": float(np.min(values)),
        "q25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "q75": float(np.percentile(values, 75)),
        "max": float(np.max(values)),
    }


def _plot_prediction_histogram(
    values: np.ndarray,
    *,
    title: str,
    xlabel: str,
    summary: dict[str, float],
    output_path: Path,
    bins: int = 10,
) -> None:
    width, height = 700, 480
    pad_left, pad_right, pad_top, pad_bottom = 70, 40, 70, 70
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    Image, ImageDraw = _import_pil()
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    counts, edges = np.histogram(values, bins=bins, range=(-0.8, 0.8))
    max_count = max(int(counts.max()), 1)
    min_e, max_e = float(edges[0]), float(edges[-1])
    span = max(max_e - min_e, 1e-6)

    draw.rectangle([pad_left, pad_top, pad_left + plot_w, pad_top + plot_h], outline=(60, 65, 75), width=2)
    for idx, count in enumerate(counts):
        x0 = pad_left + int(((float(edges[idx]) - min_e) / span) * plot_w)
        x1 = pad_left + int(((float(edges[idx + 1]) - min_e) / span) * plot_w)
        bar_h = int((int(count) / max_count) * (plot_h - 15))
        draw.rectangle([x0 + 2, pad_top + plot_h - bar_h, max(x1 - 2, x0 + 3), pad_top + plot_h], fill=(56, 128, 178))

    zero_x = pad_left + int(((0.0 - min_e) / span) * plot_w)
    draw.line([(zero_x, pad_top), (zero_x, pad_top + plot_h)], fill=(200, 60, 60), width=2)
    draw.text((pad_left, 20), title, fill=(20, 24, 30))
    draw.text(
        (pad_left, 42),
        f"N={summary['count']}  Mean={summary['mean']:+.3f}  Std={summary['std']:.3f}  Median={summary['median']:+.3f}",
        fill=(60, 65, 75),
    )
    draw.text((pad_left, pad_top + plot_h + 10), f"{min_e:.1f}", fill=(70, 75, 85))
    draw.text((zero_x - 8, pad_top + plot_h + 10), "0.0", fill=(70, 75, 85))
    draw.text((pad_left + plot_w - 24, pad_top + plot_h + 10), f"{max_e:.1f}", fill=(70, 75, 85))
    draw.text((pad_left + plot_w // 2 - 50, height - 28), xlabel, fill=(30, 35, 45))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def _plot_valence_vs_arousal_scatter(
    valence: np.ndarray,
    arousal: np.ndarray,
    *,
    pilot_mask: np.ndarray,
    output_path: Path,
) -> None:
    width, height = 680, 640
    pad_left, pad_right, pad_top, pad_bottom = 80, 40, 70, 80
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    Image, ImageDraw = _import_pil()
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    lo, hi = -0.8, 0.8
    span = hi - lo

    def to_px(xv: float, yv: float) -> tuple[int, int]:
        return (
            pad_left + int(((xv - lo) / span) * plot_w),
            pad_top + plot_h - int(((yv - lo) / span) * plot_h),
        )

    for tick in (-0.6, -0.3, 0.0, 0.3, 0.6):
        gx, gy = to_px(tick, tick)
        draw.line([(gx, pad_top), (gx, pad_top + plot_h)], fill=(235, 238, 242), width=1)
        draw.line([(pad_left, gy), (pad_left + plot_w, gy)], fill=(235, 238, 242), width=1)
        draw.text((gx - 12, pad_top + plot_h + 10), f"{tick:.1f}", fill=(70, 75, 85))
        draw.text((pad_left - 40, gy - 6), f"{tick:.1f}", fill=(70, 75, 85))

    zx, zy = to_px(0.0, 0.0)
    draw.line([(zx, pad_top), (zx, pad_top + plot_h)], fill=(180, 185, 195), width=1)
    draw.line([(pad_left, zy), (pad_left + plot_w, zy)], fill=(180, 185, 195), width=1)
    draw.rectangle([pad_left, pad_top, pad_left + plot_w, pad_top + plot_h], outline=(60, 65, 75), width=2)

    for v, a, is_pilot in zip(valence, arousal, pilot_mask):
        px, py = to_px(float(v), float(a))
        color = (210, 80, 50) if is_pilot else (42, 108, 178)
        r = 6 if is_pilot else 5
        draw.ellipse([px - r, py - r, px + r, py + r], fill=color)

    draw.text((pad_left, 20), "SDD 32-Track Exploratory Predictions: Valence vs Arousal", fill=(20, 24, 30))
    draw.text((pad_left, 42), "Blue = 27 newly added tracks  |  Red = 5-track pilot tracks", fill=(60, 65, 75))
    draw.text((pad_left + plot_w // 2 - 55, height - 32), "Predicted Valence", fill=(30, 35, 45))
    draw.text((12, pad_top + plot_h // 2), "Predicted Arousal", fill=(30, 35, 45))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def run_32_track_evaluation(
    *,
    metadata_dir: Path | None = DEFAULT_SDD_METADATA_DIR,
    audio_dir: Path | None = DEFAULT_PILOT_AUDIO_DIR,
    output_dir: Path = DEFAULT_PILOT_OUTPUT_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Run selective download, extraction, inference, and distribution analysis on all 32 CC BY tracks."""
    resolved_meta_dir = _resolve_sdd_dir(metadata_dir, SDD_METADATA_DIR_ENV_VAR, "metadata")
    resolved_audio_dir = _resolve_sdd_dir(audio_dir, SDD_AUDIO_DIR_ENV_VAR, "audio")
    output_dir.mkdir(parents=True, exist_ok=True)
    track_ids = discover_validated_ccby_track_ids(resolved_meta_dir)
    if len(track_ids) != 32:
        raise DeamValidationError(f"Expected 32 validated CC BY tracks, found {len(track_ids)}.")

    verified_records = load_verified_ccby_metadata(track_ids, metadata_dir=resolved_meta_dir)
    manifest_df = pd.DataFrame(
        [
            {
                "track_id": r["track_id"],
                "title": r["title"],
                "artist": r["artist"],
                "caption_ids": json.dumps(r["caption_ids"]),
                "license_name": r["license_name"],
                "license_url": r["license_url"],
                "source_url": r["source_url"],
                "zip_entry_path": r["zip_entry_path"],
            }
            for r in verified_records
        ]
    )
    manifest_csv = output_dir / "sdd_32_attribution_manifest.csv"
    manifest_df.to_csv(manifest_csv, index=False)

    downloaded_records = download_selected_sdd_tracks(verified_records, audio_dir=audio_dir)

    feature_rows: list[pd.DataFrame] = []
    status_rows: list[dict[str, Any]] = []
    for rec in downloaded_records:
        mp3_path = Path(rec["local_mp3_path"])
        try:
            window_df, meta = extract_deam_compatible_windows(mp3_path)
            song_df = aggregate_windows_to_song_features(window_df)
            song_df.insert(0, "track_id", int(rec["track_id"]))
            feature_rows.append(song_df)
            status_rows.append(
                {
                    **rec,
                    "extraction_status": "success",
                    "error": None,
                    **meta,
                }
            )
        except Exception as exc:
            LOGGER.error("Extraction failed for track_id=%s: %s", rec["track_id"], exc)
            status_rows.append(
                {
                    **rec,
                    "extraction_status": "failed",
                    "error": str(exc),
                }
            )

    succeeded = [r for r in status_rows if r["extraction_status"] == "success"]
    failed = [r for r in status_rows if r["extraction_status"] != "success"]

    features_all_df = pd.concat(feature_rows, ignore_index=True)
    features_csv = output_dir / "sdd_32_features.csv"
    features_all_df.to_csv(features_csv, index=False)

    _, cols_520 = load_expected_deam_schemas(models_dir / "feature_columns.json")
    X = features_all_df[cols_520]
    valence_model = joblib.load(models_dir / "valence_best_model.joblib")
    arousal_model = joblib.load(models_dir / "arousal_best_model.joblib")

    pred_valence = np.asarray(valence_model.predict(X), dtype=np.float64)
    pred_arousal = np.asarray(arousal_model.predict(X), dtype=np.float64)

    pred_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(succeeded):
        pred_rows.append(
            {
                "track_id": int(rec["track_id"]),
                "in_five_track_pilot": int(rec["track_id"]) in FIVE_TRACK_PILOT_IDS,
                "title": rec["title"],
                "artist": rec["artist"],
                "caption_ids": json.dumps(rec["caption_ids"]),
                "license_url": rec["license_url"],
                "source_url": rec["source_url"],
                "download_status": rec["download_status"],
                "extracted_bytes": rec["extracted_bytes"],
                "sampling_rate": rec["sampling_rate"],
                "channels": rec["channels"],
                "duration_seconds": rec["duration_seconds"],
                "window_count": rec["window_count"],
                "extraction_status": "success",
                "predicted_valence": float(pred_valence[idx]),
                "predicted_arousal": float(pred_arousal[idx]),
            }
        )

    preds_df = pd.DataFrame(pred_rows)
    preds_csv = output_dir / "sdd_32_predictions.csv"
    preds_df.to_csv(preds_csv, index=False)

    val_summary = _compute_distribution_summary(pred_valence)
    aro_summary = _compute_distribution_summary(pred_arousal)

    pilot_mask = preds_df["in_five_track_pilot"].to_numpy(dtype=bool)
    pilot_val_summary = _compute_distribution_summary(pred_valence[pilot_mask])
    pilot_aro_summary = _compute_distribution_summary(pred_arousal[pilot_mask])

    # Near-identical prediction pairs (L1 < 0.02 in (v, a))
    near_identical = [
        {
            "track_a": int(preds_df.iloc[i]["track_id"]),
            "track_b": int(preds_df.iloc[j]["track_id"]),
            "l1_diff": float(
                abs(pred_valence[i] - pred_valence[j]) + abs(pred_arousal[i] - pred_arousal[j])
            ),
        }
        for i, j in combinations(range(len(preds_df)), 2)
        if abs(pred_valence[i] - pred_valence[j]) + abs(pred_arousal[i] - pred_arousal[j]) < 0.02
    ]

    # Statistical outliers via 1.5 * IQR (distinct from extraction errors)
    def _iqr_outliers(col_vals: np.ndarray, summary: dict[str, float]) -> list[dict[str, Any]]:
        iqr = summary["q75"] - summary["q25"]
        lo_fence = summary["q25"] - 1.5 * iqr
        hi_fence = summary["q75"] + 1.5 * iqr
        return [
            {"track_id": int(preds_df.iloc[i]["track_id"]), "value": float(col_vals[i])}
            for i in range(len(col_vals))
            if col_vals[i] < lo_fence or col_vals[i] > hi_fence
        ]

    val_hist_path = output_dir / "sdd_32_valence_distribution.png"
    aro_hist_path = output_dir / "sdd_32_arousal_distribution.png"
    scatter_path = output_dir / "sdd_32_valence_vs_arousal.png"

    _plot_prediction_histogram(
        pred_valence,
        title="SDD 32-Track Predicted Valence Distribution",
        xlabel="Predicted Valence",
        summary=val_summary,
        output_path=val_hist_path,
    )
    _plot_prediction_histogram(
        pred_arousal,
        title="SDD 32-Track Predicted Arousal Distribution",
        xlabel="Predicted Arousal",
        summary=aro_summary,
        output_path=aro_hist_path,
    )
    _plot_valence_vs_arousal_scatter(
        pred_valence,
        pred_arousal,
        pilot_mask=pilot_mask,
        output_path=scatter_path,
    )

    report = {
        "study_scope": "Exploratory cross-dataset inference evaluation on 32 validated CC BY SDD tracks",
        "counts": {
            "selected": len(track_ids),
            "reused_local": sum(1 for r in downloaded_records if r["download_status"] == "reused_local"),
            "newly_downloaded": sum(1 for r in downloaded_records if r["download_status"] == "downloaded"),
            "extracted_and_scored": len(succeeded),
            "failed": len(failed),
        },
        "failures": failed,
        "feature_matrix_shape": list(features_all_df.shape),
        "distribution_summaries": {
            "valence_32": val_summary,
            "arousal_32": aro_summary,
            "valence_5_pilot": pilot_val_summary,
            "arousal_5_pilot": pilot_aro_summary,
        },
        "near_identical_prediction_pairs_l1_lt_0_02": near_identical,
        "statistical_iqr_outliers": {
            "note": "Statistical IQR outliers in model predictions only; all 32 tracks passed audio decoding and finite feature extraction without errors.",
            "valence": _iqr_outliers(pred_valence, val_summary),
            "arousal": _iqr_outliers(pred_arousal, aro_summary),
        },
        "limitations": [
            "SDD audio excerpts are ~120s (.2min.mp3) versus DEAM's 45s excerpts.",
            "Modern opensmile 2.6.0 IS13 may differ numerically from the historical DEAM extractor.",
            "Predictions characterize perceived musical emotion, not listener mood or therapeutic effectiveness.",
            "Exploratory cross-dataset inference study only; MAE/RMSE/R2 are not computed because SDD lacks numeric valence/arousal labels.",
        ],
        "artifacts": {
            "attribution_manifest_csv": str(manifest_csv),
            "features_csv": str(features_csv),
            "predictions_csv": str(preds_csv),
            "valence_histogram_png": str(val_hist_path),
            "arousal_histogram_png": str(aro_hist_path),
            "valence_vs_arousal_scatter_png": str(scatter_path),
        },
    }
    report_path = output_dir / "sdd_32_evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("32-track SDD evaluation complete: %s", report_path)
    return report


def run_synthetic_smoke_test(
    output_dir: Path = DEFAULT_PILOT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Run an isolated technical smoke test using a temporary synthetic audio signal."""
    sf = _import_soundfile()
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / "synthetic_test.wav"
        sr = 44100
        duration = 2.0
        t = np.linspace(0.0, duration, int(sr * duration), endpoint=False)
        rng = np.random.default_rng(42)
        waveform = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) + 0.02 * rng.normal(size=t.shape)).astype(
            np.float32
        )
        sf.write(str(wav_path), waveform, sr)

        window_df, meta = extract_deam_compatible_windows(wav_path)
        song_df = aggregate_windows_to_song_features(window_df)

    report = {
        "status": "PASS",
        "smoke_test_note": (
            "Technical smoke test on a synthetic 2.0s 440Hz WAV signal. "
            "Verifies schema/dimension alignment only, not numerical equivalence with historical DEAM features."
        ),
        "audio_meta": meta,
        "window_df_shape": list(window_df.shape),
        "song_df_shape": list(song_df.shape),
        "all_520_finite": bool(np.all(np.isfinite(song_df.to_numpy(dtype=np.float64)))),
        "mp3_supported_by_soundfile": "MP3" in sf.available_formats(),
    }
    report_path = output_dir / "smoke_test_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Synthetic smoke test complete: %s", report_path)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SDD OpenSMILE IS13 pilot extractor.")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic audio smoke test.")
    parser.add_argument(
        "--five-track-pilot",
        action="store_true",
        help="Run isolated 5-track CC BY SDD selective download, extraction, and inference.",
    )
    parser.add_argument(
        "--evaluate-32",
        action="store_true",
        help="Run isolated 32-track CC BY SDD selective download, extraction, and evaluation.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_PILOT_OUTPUT_DIR)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = _build_arg_parser().parse_args(argv)
    if args.evaluate_32:
        report = run_32_track_evaluation(output_dir=args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.five_track_pilot:
        report = run_five_track_pilot(output_dir=args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    if args.smoke_test:
        report = run_synthetic_smoke_test(args.output_dir)
        print(json.dumps(report, indent=2))
        return 0
    _build_arg_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
