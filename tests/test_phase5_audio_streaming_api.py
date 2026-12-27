import os
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app


def _setup_synthetic_catalog(tmp_path, monkeypatch, *, write_audio=True):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    sample_bytes = b"ID3" + b"0123456789ABCDEF" * 10
    if write_audio:
        (audio_dir / "172017.2min.mp3").write_bytes(sample_bytes)

    cat_path = tmp_path / "curated_music_catalog.csv"
    pd.DataFrame(
        [
            {
                "track_id": 172017,
                "title": "Fly Away",
                "artist": "Jonay",
                "predicted_valence": 0.25,
                "predicted_arousal": -0.35,
                "license_name": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "source_url": "https://example.com/172017",
                "attribution_text": "Fly Away by Jonay",
                "duration_seconds": 120.0,
                "audio_filename": "172017.2min.mp3",
                "is_available": True,
            },
        ]
    ).to_csv(cat_path, index=False)

    monkeypatch.setenv("NEUROTUNE_MUSIC_CATALOG_PATH", str(cat_path))
    monkeypatch.setenv("NEUROTUNE_AUDIO_DIR", str(audio_dir))
    return sample_bytes, audio_dir, cat_path


def test_audio_requires_authentication(isolated_test_client, tmp_path, monkeypatch):
    _setup_synthetic_catalog(tmp_path, monkeypatch)
    unauth = TestClient(app)
    resp = unauth.get("/api/music/tracks/172017/audio")
    assert resp.status_code in (401, 403)


def test_audio_unconfigured_returns_503_without_path_leak(isolated_test_client, monkeypatch):
    monkeypatch.delenv("NEUROTUNE_MUSIC_CATALOG_PATH", raising=False)
    monkeypatch.delenv("NEUROTUNE_AUDIO_DIR", raising=False)
    resp = isolated_test_client.get("/api/music/tracks/172017/audio")
    assert resp.status_code == 503
    assert "C:\\" not in resp.text


def test_audio_full_response_and_range_requests(isolated_test_client, tmp_path, monkeypatch):
    sample_bytes, _audio_dir, _cat_path = _setup_synthetic_catalog(tmp_path, monkeypatch)

    resp_full = isolated_test_client.get("/api/music/tracks/172017/audio")
    assert resp_full.status_code == 200
    assert resp_full.headers["content-type"].startswith("audio/mpeg")
    assert resp_full.headers["accept-ranges"] == "bytes"
    assert resp_full.headers["content-length"] == str(len(sample_bytes))
    assert resp_full.content == sample_bytes

    resp_range = isolated_test_client.get(
        "/api/music/tracks/172017/audio",
        headers={"Range": "bytes=0-15"},
    )
    assert resp_range.status_code == 206
    assert resp_range.headers["content-range"] == f"bytes 0-15/{len(sample_bytes)}"
    assert resp_range.headers["content-length"] == "16"
    assert resp_range.content == sample_bytes[:16]

    resp_invalid = isolated_test_client.get(
        "/api/music/tracks/172017/audio",
        headers={"Range": "bytes=999999-1000000"},
    )
    assert resp_invalid.status_code == 416
    assert resp_invalid.headers["content-range"] == f"bytes */{len(sample_bytes)}"


def test_audio_unknown_missing_and_traversal_rejected(isolated_test_client, tmp_path, monkeypatch):
    _setup_synthetic_catalog(tmp_path, monkeypatch, write_audio=False)

    resp_unknown = isolated_test_client.get("/api/music/tracks/999999/audio")
    assert resp_unknown.status_code == 404
    assert str(tmp_path) not in resp_unknown.text

    resp_missing_file = isolated_test_client.get("/api/music/tracks/172017/audio")
    assert resp_missing_file.status_code == 404
    assert str(tmp_path) not in resp_missing_file.text

    resp_malformed = isolated_test_client.get("/api/music/tracks/..%2F..%2Fetc%2Fpasswd/audio")
    assert resp_malformed.status_code in (400, 404)
    assert str(tmp_path) not in resp_malformed.text


def test_audio_symlink_escape_blocked(isolated_test_client, tmp_path, monkeypatch):
    _sample, audio_dir, _cat_path = _setup_synthetic_catalog(tmp_path, monkeypatch, write_audio=False)
    outside_file = tmp_path / "secret.mp3"
    outside_file.write_bytes(b"SECRET")
    link_path = audio_dir / "172017.2min.mp3"
    try:
        os.symlink(outside_file, link_path)
    except OSError:
        pytest.skip("OS does not permit creating symlinks without elevated privileges")

    resp = isolated_test_client.get("/api/music/tracks/172017/audio")
    assert resp.status_code == 400
    assert str(tmp_path) not in resp.text
