"""Safety-gated curated music recommendation service (Phase 5, Step 6B.4.4)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from backend.ml_integration.safety_adapter import (
    KNOWN_SUPPORT_LEVELS,
    SafetyAdapterError,
    validate_safety_assessment,
)
from ml.music_emotion.curated_catalog import (
    CuratedCatalogError,
    load_curated_catalog,
    resolve_audio_dir,
    resolve_curated_catalog_with_audio,
    resolve_track_audio_path,
)
from ml.music_emotion.recommend import (
    RECOMMENDATION_LIMITATIONS,
    recommend_music,
    validate_diversity_strength,
    validate_emotion_weights,
    validate_mode,
    validate_target_coordinate,
)

SAFETY_SUSPENDED_LIMITATION = (
    "Music recommendations were not generated because the safety assessment did not permit routine music activities."
)
NO_PLAYABLE_TRACKS_LIMITATION = (
    "No playable curated audio tracks were found in the configured audio directory."
)

ALLOWED_AUDIO_MIME_TYPES: dict[str, str] = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".m4a": "audio/mp4",
}
TRACK_ID_PATTERN = re.compile(r"^[0-9]+$")


class AudioConfigError(RuntimeError):
    """Raised when curated catalogue or audio directory configuration is missing/invalid."""


class TrackNotFoundError(LookupError):
    """Raised when a requested track ID or its audio file cannot be found."""


class UnsupportedAudioError(ValueError):
    """Raised when a track ID or audio file format is invalid or unsupported."""


def resolve_approved_track_audio(
    track_id: str,
    *,
    catalog_path: Path | str | None = None,
    audio_dir: Path | str | None = None,
) -> tuple[Path, str]:
    """Resolve an approved curated track ID to a safe local audio file and MIME type."""
    clean_id = track_id.strip() if isinstance(track_id, str) else ""
    if not TRACK_ID_PATTERN.fullmatch(clean_id):
        raise UnsupportedAudioError("Invalid track identifier.")

    try:
        catalog_df = load_curated_catalog(catalog_path)
        base_dir = resolve_audio_dir(audio_dir)
    except (FileNotFoundError, CuratedCatalogError) as exc:
        raise AudioConfigError(
            "Curated music catalogue or audio directory is not configured."
        ) from exc

    track_id_int = int(clean_id)
    matches = catalog_df[catalog_df["track_id"] == track_id_int]
    if matches.empty:
        raise TrackNotFoundError("Track not found.")

    row = matches.iloc[0]
    if not bool(row["is_available"]):
        raise TrackNotFoundError("Track is not available.")

    try:
        resolved_path = resolve_track_audio_path(
            str(row["audio_filename"]),
            audio_dir=base_dir,
        )
    except FileNotFoundError as exc:
        raise TrackNotFoundError("Audio file not found.") from exc
    except CuratedCatalogError as exc:
        raise UnsupportedAudioError("Invalid audio path.") from exc

    mime_type = ALLOWED_AUDIO_MIME_TYPES.get(resolved_path.suffix.lower())
    if mime_type is None:
        raise UnsupportedAudioError("Unsupported audio format.")

    return resolved_path, mime_type


def _extract_mandatory_guidance(assessment_safety_result: Any) -> list[dict[str, Any]]:
    if not isinstance(assessment_safety_result, dict):
        return []
    guidance = assessment_safety_result.get("mandatory_safety_guidance")
    if isinstance(guidance, list):
        return list(guidance)
    return []


def build_server_safety_gate(
    safety_assessment: Any,
    recommendation_result: Any = None,
) -> dict[str, Any]:
    """Construct a fail-closed Phase 5 safety gate from server-side assessment records.

    Never infers ``music_recommendations_allowed`` from support_level labels;
    permission is only forwarded when explicitly ``True`` in server-side data.
    """
    if not isinstance(safety_assessment, dict):
        return {
            "safety_assessment": None,
            "music_recommendations_allowed": False,
            "routine_activities_suspended": True,
            "mandatory_safety_guidance": [],
        }

    try:
        validate_safety_assessment(safety_assessment)
    except SafetyAdapterError:
        return {
            "safety_assessment": None,
            "music_recommendations_allowed": False,
            "routine_activities_suspended": True,
            "mandatory_safety_guidance": [],
        }

    rec_dict = recommendation_result if isinstance(recommendation_result, dict) else {}
    suspended_raw = rec_dict.get("routine_activities_suspended")
    routine_suspended = suspended_raw if isinstance(suspended_raw, bool) else True

    guidance_raw = rec_dict.get("mandatory_safety_guidance")
    mandatory_guidance = list(guidance_raw) if isinstance(guidance_raw, list) else []

    explicit_permission = (
        safety_assessment.get("music_recommendations_allowed") is True
        or rec_dict.get("music_recommendations_allowed") is True
    )

    return {
        "safety_assessment": safety_assessment,
        "music_recommendations_allowed": explicit_permission,
        "routine_activities_suspended": routine_suspended,
        "mandatory_safety_guidance": mandatory_guidance,
    }


def _validate_safety_gate(assessment_safety_result: Any) -> tuple[bool, str | None]:
    """Validate safety gate fail-closed; returns (is_permitted, support_level)."""
    if not isinstance(assessment_safety_result, dict):
        return False, None

    safety_assessment = assessment_safety_result.get("safety_assessment")
    if not isinstance(safety_assessment, dict):
        return False, None

    support_level = safety_assessment.get("support_level")
    if support_level not in KNOWN_SUPPORT_LEVELS:
        return False, None

    if safety_assessment.get("overall_safety_determined") is not False:
        return False, str(support_level)

    if assessment_safety_result.get("music_recommendations_allowed") is not True:
        return False, str(support_level)

    if assessment_safety_result.get("routine_activities_suspended") is True:
        return False, str(support_level)

    if support_level == "urgent_support":
        return False, "urgent_support"

    if not isinstance(assessment_safety_result.get("mandatory_safety_guidance"), list):
        return False, str(support_level)

    return True, str(support_level)


def recommend_curated_music(
    assessment_safety_result: dict[str, Any],
    *,
    target_valence: float,
    target_arousal: float,
    mode: str = "match",
    top_n: int = 5,
    valence_weight: float = 0.5,
    arousal_weight: float = 0.5,
    diversity_strength: float = 0.0,
    current_valence: float | None = None,
    current_arousal: float | None = None,
    catalog_path: Path | str | None = None,
    audio_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Generate safety-gated playable music recommendations from the curated catalog.

    Pure recommendation ranking is separated from playback session persistence;
    callers should persist selected tracks via ``backend.services.music_session_service``.
    """
    tv = validate_target_coordinate(target_valence, "target_valence")
    ta = validate_target_coordinate(target_arousal, "target_arousal")
    cv = (
        validate_target_coordinate(current_valence, "current_valence")
        if current_valence is not None
        else None
    )
    ca = (
        validate_target_coordinate(current_arousal, "current_arousal")
        if current_arousal is not None
        else None
    )
    validated_mode = validate_mode(mode)
    vw, aw = validate_emotion_weights(valence_weight, arousal_weight)
    div = validate_diversity_strength(diversity_strength)

    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be a positive integer, got {top_n!r}.")

    current_profile = (
        {"valence": cv, "arousal": ca} if cv is not None and ca is not None else None
    )
    target_profile = {"valence": tv, "arousal": ta}

    safety_ok, support_level = _validate_safety_gate(assessment_safety_result)
    mandatory_guidance = _extract_mandatory_guidance(assessment_safety_result)

    if not safety_ok:
        return {
            "status": "safety_suspended",
            "support_level": support_level,
            "music_recommendations_allowed": False,
            "mandatory_safety_guidance": mandatory_guidance,
            "mode": validated_mode,
            "target_profile": target_profile,
            "current_profile": current_profile,
            "recommendations": [],
            "limitations": [SAFETY_SUSPENDED_LIMITATION, *RECOMMENDATION_LIMITATIONS],
        }

    resolved_df = resolve_curated_catalog_with_audio(
        catalog_path=catalog_path,
        audio_dir=audio_dir,
        strict=False,
    )
    playable_df = resolved_df[resolved_df["is_available"] == True].copy()

    if playable_df.empty:
        return {
            "status": "no_playable_tracks",
            "support_level": support_level,
            "music_recommendations_allowed": True,
            "mandatory_safety_guidance": mandatory_guidance,
            "mode": validated_mode,
            "target_profile": target_profile,
            "current_profile": current_profile,
            "recommendations": [],
            "limitations": [NO_PLAYABLE_TRACKS_LIMITATION, *RECOMMENDATION_LIMITATIONS],
        }

    effective_top_n = min(top_n, len(playable_df))
    catalog_for_rec = playable_df.rename(columns={"track_id": "song_id"})

    rec_result = recommend_music(
        target_valence=tv,
        target_arousal=ta,
        mode=validated_mode,
        top_n=effective_top_n,
        valence_weight=vw,
        arousal_weight=aw,
        diversity_strength=div,
        current_valence=cv,
        current_arousal=ca,
        catalog_df=catalog_for_rec,
    )

    meta_by_id = playable_df.set_index("track_id").to_dict(orient="index")
    enriched_recs: list[dict[str, Any]] = []
    for item in rec_result["recommendations"]:
        tid_int = int(item["song_id"])
        meta = meta_by_id[tid_int]
        enriched_recs.append(
            {
                **item,
                "track_id": str(tid_int),
                "title": str(meta["title"]),
                "artist": str(meta["artist"]),
                "duration_seconds": float(meta["duration_seconds"]),
                "license_name": str(meta["license_name"]),
                "license_url": str(meta["license_url"]),
                "source_url": str(meta["source_url"]),
                "attribution_text": str(meta["attribution_text"]),
                "playback_url": f"/api/music/tracks/{tid_int}/audio",
            }
        )

    return {
        "status": "ok",
        "support_level": support_level,
        "music_recommendations_allowed": True,
        "mandatory_safety_guidance": mandatory_guidance,
        "mode": validated_mode,
        "target_profile": rec_result["target_profile"],
        "current_profile": rec_result["current_profile"],
        "weights": rec_result["weights"],
        "diversity_strength": rec_result["diversity_strength"],
        "recommendations": enriched_recs,
        "limitations": list(rec_result["limitations"]),
    }
