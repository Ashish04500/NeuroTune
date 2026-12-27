import { useEffect, useRef, useState } from "react";

const TARGET_PRESETS = [
  { id: "calm", label: "Calm & Grounded", valence: 0.25, arousal: -0.45 },
  { id: "warm", label: "Warm & Uplifting", valence: 0.6, arousal: 0.25 },
  { id: "focus", label: "Steady Focus", valence: 0.15, arousal: -0.1 },
  { id: "energy", label: "Gentle Energy", valence: 0.55, arousal: 0.55 },
];

function isApprovedPlaybackUrl(url) {
  return (
    typeof url === "string" &&
    /^\/api\/music\/tracks\/\d+\/audio$/.test(url)
  );
}

function isSafeHttpUrl(url) {
  return typeof url === "string" && /^https?:\/\//i.test(url);
}

function formatDuration(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) {
    return null;
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export default function Phase5MusicRecommendations({
  assessmentId,
  token,
  apiBaseUrl,
  routineSuspended,
  urgent,
}) {
  const [selectedPreset, setSelectedPreset] = useState("calm");
  const [targetValence, setTargetValence] = useState(0.25);
  const [targetArousal, setTargetArousal] = useState(-0.45);
  const [mode, setMode] = useState("match");
  const [loadingRecs, setLoadingRecs] = useState(false);
  const [recError, setRecError] = useState("");
  const [recData, setRecData] = useState(null);

  const [activeTrackId, setActiveTrackId] = useState(null);
  const [audioUrl, setAudioUrl] = useState("");
  const [loadingAudio, setLoadingAudio] = useState(false);
  const [audioError, setAudioError] = useState("");
  const [autoplayNotice, setAutoplayNotice] = useState("");

  const audioRef = useRef(null);
  const objectUrlRef = useRef("");
  const abortRef = useRef(null);
  const requestSeqRef = useRef(0);

  function releaseAudioResources() {
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.removeAttribute("src");
      audioRef.current.load();
    }
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = "";
    }
  }

  function cleanupAudio() {
    releaseAudioResources();
    setAudioUrl("");
    setActiveTrackId(null);
    setLoadingAudio(false);
    setAutoplayNotice("");
  }

  useEffect(() => {
    return () => {
      releaseAudioResources();
    };
  }, []);

  useEffect(() => {
    if (!token || routineSuspended || urgent) {
      releaseAudioResources();
    }
  }, [token, routineSuspended, urgent]);

  useEffect(() => {
    if (!audioUrl || !audioRef.current) return;
    const playPromise = audioRef.current.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch(() => {
        setAutoplayNotice("Browser autoplay was paused. Press Play on the audio controls below.");
      });
    }
  }, [audioUrl]);

  if (!assessmentId || routineSuspended || urgent) {
    return null;
  }

  function applyPreset(preset) {
    setSelectedPreset(preset.id);
    setTargetValence(preset.valence);
    setTargetArousal(preset.arousal);
  }

  async function fetchRecommendations(event) {
    event.preventDefault();
    if (!token) {
      setRecError("Your session expired. Please sign in again.");
      return;
    }

    setLoadingRecs(true);
    setRecError("");
    cleanupAudio();
    setAudioError("");

    try {
      const response = await fetch(
        `${apiBaseUrl}/api/assessments/completed/${assessmentId}/music-recommendations`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${token}`,
          },
          body: JSON.stringify({
            target_valence: Number(targetValence),
            target_arousal: Number(targetArousal),
            mode,
            top_n: 5,
            valence_weight: 0.5,
            arousal_weight: 0.5,
            diversity_strength: 0.0,
          }),
        }
      );

      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (response.status === 401) {
          throw new Error("Your session expired. Please sign in again.");
        }
        if (response.status === 503) {
          throw new Error("Curated music catalogue or audio is not configured on the server.");
        }
        const detail = typeof data.detail === "string" ? data.detail : "Could not load music recommendations.";
        throw new Error(detail);
      }

      setRecData(data);
      if (data.status === "safety_suspended") {
        cleanupAudio();
      }
    } catch (err) {
      setRecError(err.message || "Network error while loading music recommendations.");
    } finally {
      setLoadingRecs(false);
    }
  }

  async function playTrack(track) {
    if (!token) {
      setAudioError("Your session expired. Please sign in again.");
      return;
    }
    if (!isApprovedPlaybackUrl(track.playback_url)) {
      setAudioError("This track does not have an approved playback URL.");
      return;
    }

    const seq = ++requestSeqRef.current;
    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;

    setLoadingAudio(true);
    setAudioError("");
    setAutoplayNotice("");
    setActiveTrackId(track.track_id);

    try {
      const response = await fetch(`${apiBaseUrl}${track.playback_url}`, {
        method: "GET",
        headers: {
          Authorization: `Bearer ${token}`,
        },
        signal: controller.signal,
      });

      if (seq !== requestSeqRef.current) return;

      if (!response.ok) {
        if (response.status === 401) {
          throw new Error("Your session expired. Please sign in again.");
        }
        if (response.status === 404) {
          throw new Error("Audio file for this track is unavailable.");
        }
        if (response.status === 503) {
          throw new Error("Music audio directory is not configured on the server.");
        }
        throw new Error("Unable to stream this audio track.");
      }

      const contentType = (response.headers.get("content-type") || "").toLowerCase();
      if (!contentType.startsWith("audio/")) {
        throw new Error("Server returned an unsupported audio format.");
      }

      const blob = await response.blob();
      if (seq !== requestSeqRef.current) return;

      if (objectUrlRef.current) {
        URL.revokeObjectURL(objectUrlRef.current);
      }
      const nextUrl = URL.createObjectURL(blob);
      objectUrlRef.current = nextUrl;
      setAudioUrl(nextUrl);
    } catch (err) {
      if (err.name === "AbortError") return;
      if (seq === requestSeqRef.current) {
        setAudioError(err.message || "Audio playback failed.");
        setActiveTrackId(null);
      }
    } finally {
      if (seq === requestSeqRef.current) {
        setLoadingAudio(false);
      }
    }
  }

  const activeTrack = recData?.recommendations?.find(
    (item) => item.track_id === activeTrackId
  );

  return (
    <section className="recommendation-section music-phase5-section">
      <div className="section-heading">
        <span className="section-kicker">CURATED MUSIC EXPLORATION</span>
        <h2>Optional music suggestions</h2>
        <p className="muted">
          Choose a music mood preference below. These coordinates reflect your
          selected music preference, not a clinical or diagnostic inference.
        </p>
      </div>

      <form className="music-target-form" onSubmit={fetchRecommendations}>
        <div className="music-presets" role="group" aria-label="Music mood preference presets">
          {TARGET_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              className={selectedPreset === preset.id ? "preset-chip active" : "preset-chip"}
              onClick={() => applyPreset(preset)}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="music-controls-grid">
          <label>
            Mood brightness (valence: {Number(targetValence).toFixed(2)})
            <input
              type="range"
              min="-1"
              max="1"
              step="0.05"
              value={targetValence}
              onChange={(e) => {
                setSelectedPreset("");
                setTargetValence(Number(e.target.value));
              }}
            />
          </label>
          <label>
            Energy level (arousal: {Number(targetArousal).toFixed(2)})
            <input
              type="range"
              min="-1"
              max="1"
              step="0.05"
              value={targetArousal}
              onChange={(e) => {
                setSelectedPreset("");
                setTargetArousal(Number(e.target.value));
              }}
            />
          </label>
          <label>
            Mode
            <select value={mode} onChange={(e) => setMode(e.target.value)}>
              <option value="match">Match preference</option>
              <option value="shift">Shift toward target</option>
            </select>
          </label>
        </div>

        <div className="music-submit-row">
          <button className="primary-button" type="submit" disabled={loadingRecs}>
            {loadingRecs ? "Finding tracks..." : "Get curated music suggestions"}
          </button>
        </div>
      </form>

      {recError && <div className="error-message">{recError}</div>}

      {recData?.status === "safety_suspended" && (
        <div className="routine-suspended-card" role="status">
          <h3>Music suggestions paused for safety</h3>
          <p>
            The server safety gate did not permit routine music recommendations
            for this assessment.
          </p>
          {Array.isArray(recData.mandatory_safety_guidance) &&
            recData.mandatory_safety_guidance.length > 0 && (
              <ul className="music-guidance-list">
                {recData.mandatory_safety_guidance.map((g, idx) => (
                  <li key={g.recommendation_id || idx}>
                    <strong>{g.title || "Support guidance"}:</strong>{" "}
                    {g.description || g.reason || "Please prioritize human support."}
                  </li>
                ))}
              </ul>
            )}
        </div>
      )}

      {recData?.status === "no_playable_tracks" && (
        <div className="notice-card">
          <strong>No playable tracks available</strong>
          <p>No playable curated audio tracks were found on the server.</p>
        </div>
      )}

      {recData?.status === "ok" && Array.isArray(recData.recommendations) && (
        <div className="music-results-stack">
          {audioError && <div className="error-message">{audioError}</div>}

          {activeTrack && (
            <div className="music-player-bar">
              <div className="music-player-meta">
                <strong>
                  {loadingAudio
                    ? `Loading ${activeTrack.title}...`
                    : `Now playing: ${activeTrack.title}`}
                </strong>
                <span className="muted"> — {activeTrack.artist}</span>
              </div>
              {autoplayNotice && <p className="music-autoplay-note">{autoplayNotice}</p>}
              {audioUrl && (
                <audio
                  ref={audioRef}
                  className="music-audio-element"
                  controls
                  src={audioUrl}
                />
              )}
            </div>
          )}

          <div className="recommendation-grid">
            {recData.recommendations.map((track) => {
              const duration = formatDuration(track.duration_seconds);
              const isPlaying = activeTrackId === track.track_id;
              return (
                <article key={track.track_id} className="recommendation-card">
                  <div className="rec-head">
                    <span className="rec-rank">#{track.rank}</span>
                    {duration && <span className="rec-category">{duration}</span>}
                  </div>
                  <h3>{track.title}</h3>
                  <p className="muted">{track.artist}</p>
                  <p className="rec-reason">{track.explanation}</p>
                  <div className="music-attribution">
                    <small>{track.attribution_text}</small>
                    <div className="music-links">
                      {isSafeHttpUrl(track.license_url) && (
                        <a href={track.license_url} target="_blank" rel="noreferrer">
                          {track.license_name}
                        </a>
                      )}
                      {isSafeHttpUrl(track.source_url) && (
                        <a href={track.source_url} target="_blank" rel="noreferrer">
                          Source
                        </a>
                      )}
                    </div>
                  </div>
                  <div className="music-track-actions">
                    <button
                      type="button"
                      className={isPlaying ? "secondary-button" : "primary-button"}
                      disabled={loadingAudio && isPlaying}
                      onClick={() => playTrack(track)}
                    >
                      {loadingAudio && isPlaying
                        ? "Loading..."
                        : isPlaying
                          ? "Reload track"
                          : "Play track"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
