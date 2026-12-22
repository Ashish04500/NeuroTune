import LandingPage from "./LandingPage";
import { useEffect, useMemo, useRef, useState } from "react";
import questionnaire from "./data/questionnaire.json";
import "./App.css";
import "./Journal.css";
import "./YogaMedia.css";
import "./GetHelpFacilities.css";

const API = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
const TOKEN_KEY = "neurotune_access_token";

async function apiRequest(path, options = {}, token = null) {
  const headers = {
    "Content-Type": "application/json",
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...options.headers,
  };

  const response = await fetch(`${API}${path}`, { ...options, headers });
  const data = await response.json().catch(() => ({}));

  if (!response.ok) {
    const detail = data.detail;
    throw new Error(
      typeof detail === "string"
        ? detail
        : Array.isArray(detail)
          ? detail.map((item) => item.msg).join(", ")
          : "Request failed. Please try again."
    );
  }

  return data;
}

function AuthScreen({ onAuthenticated, initialMode = "login", onBack, onShowHelp }) {
  const [mode, setMode] = useState(initialMode);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [form, setForm] = useState({
    full_name: "",
    email: "",
    password: "",
    date_of_birth: "",
    college_name: "",
    department: "",
    course: "",
    academic_year: "",
  });

  function update(event) {
    setForm({ ...form, [event.target.name]: event.target.value });
  }

  function calculateAge(dateOfBirth) {
    if (!dateOfBirth) return null;
    const parts = dateOfBirth.split("-").map(Number);
    if (parts.length !== 3 || parts.some((part) => !Number.isFinite(part))) return null;
    const [year, month, day] = parts;
    const dob = new Date(year, month - 1, day);
    if (
      dob.getFullYear() !== year ||
      dob.getMonth() !== month - 1 ||
      dob.getDate() !== day
    ) return null;

    const today = new Date();
    let age = today.getFullYear() - year;
    if (
      today.getMonth() < month - 1 ||
      (today.getMonth() === month - 1 && today.getDate() < day)
    ) age -= 1;
    return age;
  }

  async function submit(event) {
    event.preventDefault();
    setError("");

    if (mode === "register") {
      const age = calculateAge(form.date_of_birth);
      if (age === null || age < 0) {
        setError("Please enter a valid date of birth.");
        return;
      }
      if (age < 18 || age > 28) {
        setError("NeuroTune registration is currently available only to students aged 18 to 28.");
        return;
      }
    }

    setBusy(true);

    try {
      const payload =
        mode === "login"
          ? { email: form.email, password: form.password }
          : form;

      const result = await apiRequest(`/api/auth/${mode === "login" ? "login" : "register"}`, {
        method: "POST",
        body: JSON.stringify(payload),
      });

      localStorage.setItem(TOKEN_KEY, result.access_token);
      onAuthenticated(result.student, result.access_token);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-layout">
      <section className="auth-brand">
        <div className="brand-mark">N</div>
        <p className="eyebrow">STUDENT WELLNESS COMPANION</p>
        <h1>Make space for how you feel.</h1>
        <p className="brand-copy">
          A student well-being prototype that explores emotional check-ins
          and personalized wellness recommendations.
        </p>
        <div className="brand-note">
          <span className="pulse-dot" />
          Your check-in. Your pace. Your space.
        </div>
      </section>

      <section className="auth-panel">
        <div className="auth-card">
    <button
  type="button"
  className="text-button auth-back-button"
  onClick={onBack}
>
  ← Back to home
</button>
          <button type="button" className="text-button auth-help-link" onClick={onShowHelp}>Get Help / Support</button>
          <p className="eyebrow">WELCOME TO NEUROTUNE</p>
          <h2>{mode === "login" ? "Welcome back" : "Create your account"}</h2>
          <p className="muted">
            {mode === "login"
              ? "Sign in to continue your wellness check-in."
              : "Set up your student profile to get started."}
          </p>

          <div className="auth-tabs">
            <button className={mode === "login" ? "active" : ""} onClick={() => { setMode("login"); setError(""); }}>
              Sign in
            </button>
            <button className={mode === "register" ? "active" : ""} onClick={() => { setMode("register"); setError(""); }}>
              Register
            </button>
          </div>

          <form onSubmit={submit} className="form-stack">
            {mode === "register" && (
              <>
                <label>Full name<input name="full_name" value={form.full_name} onChange={update} minLength={2} required /></label>
                <label>
                  Date of birth
                  <input
                    name="date_of_birth"
                    type="date"
                    value={form.date_of_birth}
                    onChange={update}
                    max={new Date().toLocaleDateString("en-CA")}
                    required
                  />
                  <small className="muted">You must be between 18 and 28 years old to register.</small>
                </label>
              </>
            )}
            <label>Email address<input name="email" type="email" value={form.email} onChange={update} required /></label>
            <label>Password<input name="password" type="password" value={form.password} onChange={update} minLength={8} required /></label>

            {mode === "register" && (
              <>
                <label>College / Institution<input name="college_name" value={form.college_name} onChange={update} required /></label>
                <label>Department<input name="department" value={form.department} onChange={update} required /></label>
                <label>Course<input name="course" value={form.course} onChange={update} required /></label>
                <label>Academic year<input name="academic_year" placeholder="e.g. 3rd Year" value={form.academic_year} onChange={update} required /></label>
              </>
            )}

            {error && <div className="error-message" role="alert">{error}</div>}
            <button className="primary-button" disabled={busy}>
              {busy ? "Please wait..." : mode === "login" ? "Sign in" : "Create account"}
            </button>
          </form>
          <p className="auth-foot">Your account is protected by authenticated access.</p>
        </div>
      </section>
    </main>
  );
}

function distanceInKm(fromLat, fromLon, toLat, toLon) {
  const toRadians = (value) => (value * Math.PI) / 180;
  const earthRadiusKm = 6371;
  const dLat = toRadians(toLat - fromLat);
  const dLon = toRadians(toLon - fromLon);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRadians(fromLat)) *
      Math.cos(toRadians(toLat)) *
      Math.sin(dLon / 2) ** 2;
  return earthRadiusKm * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function facilityAddress(tags = {}) {
  const street = [tags["addr:housenumber"], tags["addr:street"]]
    .filter(Boolean)
    .join(" ");
  return [
    street,
    tags["addr:suburb"],
    tags["addr:city"] || tags["addr:town"] || tags["addr:village"],
    tags["addr:state"],
    tags["addr:postcode"],
  ].filter(Boolean).join(", ") || tags["addr:full"] || "Address not listed in map data";
}

function GetHelpPage({ onBack }) {
  const [facilities, setFacilities] = useState([]);
  const [location, setLocation] = useState(null);
  const [locationLabel, setLocationLabel] = useState("");
  const [placeQuery, setPlaceQuery] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [searched, setSearched] = useState(false);

  async function searchFacilities(lat, lon, label) {
    setBusy(true);
    setError("");
    setFacilities([]);
    setLocation({ lat, lon });
    setLocationLabel(label);
    setSearched(true);

    const overpassQuery = `[out:json][timeout:25];(nwr(around:10000,${lat},${lon})[amenity~"^(hospital|clinic|doctors)$"];nwr(around:10000,${lat},${lon})[healthcare~"^(hospital|clinic|doctor|psychotherapist|counselling)$"];);out center tags;`;

    try {
      const response = await fetch("https://overpass-api.de/api/interpreter", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8" },
        body: `data=${encodeURIComponent(overpassQuery)}`,
      });
      if (!response.ok) throw new Error("The nearby facility service is temporarily unavailable. Please try again later.");
      const data = await response.json();
      const unique = new Map();

      (data.elements || []).forEach((item) => {
        const itemLat = item.lat ?? item.center?.lat;
        const itemLon = item.lon ?? item.center?.lon;
        if (!Number.isFinite(itemLat) || !Number.isFinite(itemLon)) return;
        const tags = item.tags || {};
        const name = tags.name || tags["name:en"];
        if (!name) return;
        const distance = distanceInKm(lat, lon, itemLat, itemLon);
        const kind = tags.amenity || tags.healthcare || "Healthcare facility";
        unique.set(`${item.type}-${item.id}`, {
          id: `${item.type}-${item.id}`,
          name,
          kind: String(kind).replaceAll("_", " "),
          address: facilityAddress(tags),
          phone: tags.phone || tags["contact:phone"] || tags["contact:mobile"] || "",
          website: tags.website || tags["contact:website"] || "",
          lat: itemLat,
          lon: itemLon,
          distance,
        });
      });

      const sorted = [...unique.values()].sort((a, b) => a.distance - b.distance);
      setFacilities(sorted);
      if (!sorted.length) {
        setError("No named healthcare facilities were found in the 10 km map-data search. Try another location or a wider area.");
      }
    } catch (err) {
      setError(err.message || "Could not load nearby facilities. Check your internet connection and try again.");
    } finally {
      setBusy(false);
    }
  }

  function findNearMe() {
    setError("");
    if (!navigator.geolocation) {
      setError("This browser does not support location access. Search by city or PIN code instead.");
      return;
    }
    setBusy(true);
    navigator.geolocation.getCurrentPosition(
      async (position) => {
        const { latitude, longitude } = position.coords;
        await searchFacilities(latitude, longitude, "Your current location");
      },
      () => {
        setBusy(false);
        setError("Location permission was not granted or your location could not be detected. You can search by city or PIN code instead.");
      },
      { enableHighAccuracy: false, timeout: 12000, maximumAge: 60000 }
    );
  }

  async function searchByPlace(event) {
    event.preventDefault();
    const query = placeQuery.trim();
    if (!query) {
      setError("Enter a city, area or PIN code first.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const url = `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=1&countrycodes=in&q=${encodeURIComponent(query)}`;
      const response = await fetch(url, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("Location search is temporarily unavailable. Please try again.");
      const results = await response.json();
      if (!results.length) throw new Error("We couldn't find that place in India. Check the spelling or try a nearby city or PIN code.");
      await searchFacilities(Number(results[0].lat), Number(results[0].lon), results[0].display_name);
    } catch (err) {
      setBusy(false);
      setError(err.message || "Could not find that location.");
    }
  }

  const mapBounds = location
    ? `${location.lon - 0.08},${location.lat - 0.06},${location.lon + 0.08},${location.lat + 0.06}`
    : "";

  return (
    <div className="app-shell get-help-page">
      <header className="topbar">
        <a className="wordmark" href="#help-top" onClick={onBack}>
          <span className="brand-mark small">N</span> NeuroTune
        </a>
        <button type="button" className="text-button" onClick={onBack}>← Back</button>
      </header>

      <main className="results-wrap" id="help-top">
        <p className="eyebrow">SUPPORT THAT IS AVAILABLE ACROSS INDIA</p>
        <h1>You don't have to handle everything alone.</h1>
        <p className="muted results-intro">
          National support services and nearby in-person care options. You can use this page without signing in.
        </p>

        <section className="help-emergency-card" aria-labelledby="emergency-title">
          <span className="help-kicker">IMMEDIATE DANGER</span>
          <h2 id="emergency-title">Emergency response — 112</h2>
          <p>If you or someone else is in immediate danger, needs urgent medical help, or may act on thoughts of self-harm, call 112 now or go to the nearest hospital emergency department.</p>
          <a className="help-call-button help-call-urgent" href="tel:112">Call 112</a>
          <a className="help-source-link" href="https://112.gov.in/" target="_blank" rel="noreferrer">Official 112 website ↗</a>
        </section>

        <section className="help-service-card" aria-labelledby="telemanas-title">
          <div className="help-service-icon" aria-hidden="true">♡</div>
          <div className="help-service-content">
            <span className="help-kicker">MENTAL HEALTH SUPPORT · INDIA</span>
            <h2 id="telemanas-title">Tele-MANAS</h2>
            <p>Free, 24×7 tele-mental-health support through the Government of India's Tele-MANAS service.</p>
            <div className="help-number-list">
              <a href="tel:14416"><strong>14416</strong><span>Call Tele-MANAS</span></a>
              <a href="tel:18008914416"><strong>1-800-891-4416</strong><span>Alternate toll-free number</span></a>
            </div>
            <a className="help-source-link" href="https://telemanas.mohfw.gov.in/" target="_blank" rel="noreferrer">Tele-MANAS official website ↗</a>
          </div>
        </section>

        <section className="help-nearby-section" aria-labelledby="nearby-title">
          <div className="help-nearby-heading">
            <div>
              <span className="help-kicker">IN-PERSON CARE</span>
              <h2 id="nearby-title">Find healthcare facilities near you</h2>
              <p>Search nearby hospitals, clinics, doctors and mental-health services.</p>
            </div>
            <span className="help-nearby-symbol" aria-hidden="true">⌖</span>
          </div>

          <div className="help-location-actions">
            <button type="button" className="help-location-button" onClick={findNearMe} disabled={busy}>
              {busy ? "Searching…" : "◎ Find near me"}
            </button>
            <span className="help-or-label">or search manually</span>
            <form className="help-place-form" onSubmit={searchByPlace}>
              <input
                type="text"
                value={placeQuery}
                onChange={(event) => setPlaceQuery(event.target.value)}
                placeholder="Enter city, area or PIN code"
                aria-label="City, area or PIN code"
              />
              <button type="submit" disabled={busy}>Search</button>
            </form>
          </div>

          <p className="help-location-privacy">Your GPS location is used only for this search and is not saved in your NeuroTune account. If you choose GPS, your coordinates are sent to OpenStreetMap services to find facilities.</p>
          {error && <p className="help-search-message" role="status">{error}</p>}
          {location && <p className="help-results-caption">Showing map-listed facilities within 10 km of: <strong>{locationLabel}</strong></p>}

          {location && (
            <div className="help-map-wrap">
              <iframe
                title="Map of the searched area"
                src={`https://www.openstreetmap.org/export/embed.html?bbox=${encodeURIComponent(mapBounds)}&layer=mapnik&marker=${location.lat}%2C${location.lon}`}
                loading="lazy"
                referrerPolicy="no-referrer"
              />
              <a href={`https://www.openstreetmap.org/?mlat=${location.lat}&mlon=${location.lon}#map=14/${location.lat}/${location.lon}`} target="_blank" rel="noreferrer">Open larger map ↗</a>
            </div>
          )}

          {busy && <div className="help-search-loading" role="status">Searching map data for nearby healthcare facilities…</div>}
          {!busy && searched && facilities.length > 0 && (
            <div className="help-facility-results">
              <div className="help-facility-results-head"><h3>Nearby facilities</h3><span>{facilities.length} found</span></div>
              {facilities.map((facility) => (
                <article className="help-facility-card" key={facility.id}>
                  <div className="help-facility-card-top">
                    <div><span className="help-facility-type">{facility.kind}</span><h4>{facility.name}</h4></div>
                    <strong className="help-facility-distance">{facility.distance < 1 ? `${Math.round(facility.distance * 1000)} m` : `${facility.distance.toFixed(1)} km`}</strong>
                  </div>
                  <p className="help-facility-address">⌖ {facility.address}</p>
                  <div className="help-facility-actions">
                    {facility.phone ? <a href={`tel:${facility.phone.replace(/[^+\d]/g, "")}`}>☎ {facility.phone}</a> : <span className="help-no-phone">Phone number not listed</span>}
                    <a href={`https://www.google.com/maps/dir/?api=1&destination=${facility.lat},${facility.lon}`} target="_blank" rel="noreferrer">Get directions ↗</a>
                    {facility.website && <a href={facility.website.startsWith("http") ? facility.website : `https://${facility.website}`} target="_blank" rel="noreferrer">Website ↗</a>}
                  </div>
                </article>
              ))}
            </div>
          )}
        </section>

        <section className="help-guidance-card">
          <h2>Looking for in-person professional care?</h2>
          <p>You can visit the psychiatry or mental-health outpatient department at a government medical college or hospital. If the situation is urgent, go directly to the nearest hospital emergency department. For immediate danger, call 112.</p>
          <p className="help-small-note">Facility listings come from OpenStreetMap community data. They may be incomplete or out of date; call the facility to confirm its services, phone number, hours and availability before travelling.</p>
        </section>

        <div className="help-disclaimer" role="note">
          <strong>Important:</strong> NeuroTune is a student wellbeing prototype, not a healthcare provider, crisis line, or emergency service. This page cannot assess emergencies or connect you to a responder. If you are unsure what to do in an immediate crisis, call 112 or seek urgent in-person help.
        </div>
      </main>
      <footer className="site-footer">NeuroTune · Student well-being prototype · Support information for India</footer>
    </div>
  );
}

function QuestionInput({ question, value, onChange }) {
  const options = question.options || [];

  if (question.response_type === "multi_select") {
    const selected = Array.isArray(value) ? value : [];

    function toggle(option) {
      const exclusive = ["None", "Prefer not to answer", "No preference"];
      if (selected.includes(option)) {
        onChange(selected.filter((item) => item !== option));
      } else if (exclusive.includes(option)) {
        onChange([option]);
      } else {
        onChange([...selected.filter((item) => !exclusive.includes(item)), option]);
      }
    }

    return (
      <div className="option-grid">
        {options.map((option) => (
          <label className={`choice-chip ${selected.includes(option) ? "chosen" : ""}`} key={option}>
            <input type="checkbox" checked={selected.includes(option)} onChange={() => toggle(option)} />
            <span>{option}</span>
          </label>
        ))}
      </div>
    );
  }

  return (
    <div className="option-list">
      {options.map((option, index) => (
        <label className={`option-row ${value === option ? "chosen" : ""}`} key={option}>
          <input
            type="radio"
            name={question.question_id}
            value={option}
            checked={value === option}
            onChange={() => onChange(option)}
          />
          <span className="option-index">{String.fromCharCode(65 + index)}</span>
          <span>{option}</span>
        </label>
      ))}
    </div>
  );
}

function Assessment({ token, onResult, onLogout, onShowHelp, onShowJournal, onShowProgress, onShowQuickReset }) {
  const [responses, setResponses] = useState({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const questions = questionnaire.questions;
  const answered = useMemo(
    () => questions.filter((question) => {
      const value = responses[question.question_id];
      return Array.isArray(value) ? value.length > 0 : Boolean(value);
    }).length,
    [questions, responses]
  );

  const groups = [
    { id: "anxiety", title: "Anxiety check-in", subtitle: "The following questions ask about the past two weeks." },
    { id: "depression", title: "Mood check-in", subtitle: "Continue with the next set of questions about the past two weeks." },
    { id: "student_context", title: "Your current context", subtitle: "A little about what's happening in your student life." },
    { id: "intervention_preferences", title: "Your preferences", subtitle: "Tell us what kinds of activities you might enjoy." },
  ];

  async function submit(event) {
    event.preventDefault();
    setError("");

    if (answered !== questions.length) {
      setError(`Please answer all questions. ${questions.length - answered} remaining.`);
      return;
    }

    setBusy(true);
    try {
      const result = await apiRequest(
        "/api/assessments/complete",
        {
          method: "POST",
          body: JSON.stringify({
            assessment_data: {
              questionnaire_version: "v1",
              responses,
            },
            top_k: 5,
          }),
        },
        token
      );
      onResult(result);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  let questionNumber = 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#top"><span className="brand-mark small">N</span> NeuroTune</a>
        <div className="topbar-right">
          <span className="secure-label">Private student check-in</span>
          <button type="button" className="text-button" onClick={onShowJournal}>Mood Journal</button>
          <button type="button" className="text-button" onClick={onShowProgress}>My Progress</button>
          <button type="button" className="text-button" onClick={onShowQuickReset}>Quick Reset</button>
          <button type="button" className="text-button" onClick={onShowHelp}>Get Help</button>
          <button className="text-button" onClick={onLogout}>Sign out</button>
        </div>
      </header>

      <main className="assessment-wrap" id="top">
        <div className="page-intro">
          <p className="eyebrow">YOUR WELLNESS CHECK-IN</p>
          <h1>A moment to check in with yourself.</h1>
          <p className="muted">Take your time. There are no right or wrong answers.</p>
        </div>

        <div className="progress-card">
          <div className="progress-meta"><span>Assessment progress</span><strong>{answered} / {questions.length}</strong></div>
          <div className="progress-track"><div style={{ width: `${(answered / questions.length) * 100}%` }} /></div>
        </div>

        <div className="notice-card">
          <strong>Prototype notice</strong>
          <p>{questionnaire.prototype_notice} This questionnaire is not a diagnosis, medical advice, or an emergency service. If you may be in immediate danger or might hurt yourself, contact local emergency services or a trusted person or qualified professional now. Do not wait for this assessment.</p>
        </div>

        <form onSubmit={submit}>
          {groups.map((group) => {
            const groupQuestions = questions.filter((question) => question.domain === group.id);
            if (!groupQuestions.length) return null;

            return (
              <section className="question-section" key={group.id}>
                <div className="section-heading">
                  <span className="section-kicker">{groupQuestions.length} QUESTIONS</span>
                  <h2>{group.title}</h2>
                  <p className="muted">{group.subtitle}</p>
                </div>

                {groupQuestions.map((question) => {
                  questionNumber += 1;
                  return (
                    <article className="question-card" key={question.question_id}>
                      <div className="question-title">
                        <span className="question-number">{String(questionNumber).padStart(2, "0")}</span>
                        <h3>{question.question_text}</h3>
                      </div>
                      <QuestionInput
                        question={question}
                        value={responses[question.question_id]}
                        onChange={(value) => setResponses((previous) => ({ ...previous, [question.question_id]: value }))}
                      />
                    </article>
                  );
                })}
              </section>
            );
          })}

          {error && <div className="error-message" role="alert">{error}</div>}
          <div className="submit-row">
            <span className="muted">{answered} of {questions.length} answered</span>
            <button className="primary-button submit-button" disabled={busy}>
              {busy ? "Generating your results..." : "Submit check-in"}
            </button>
          </div>
        </form>
      </main>
      <footer className="site-footer">NeuroTune · Student well-being prototype</footer>
    </div>
  );
}

function RecommendationCards({ items, mandatory = false }) {
  if (!items.length) return null;

  return (
    <div className="recommendation-grid">
      {items.map((item, index) => (
        <article
          className={`recommendation-card${mandatory ? " mandatory-card" : ""}`}
          key={item.recommendation_id || `${mandatory ? "required" : "optional"}-${index}`}
        >
          <div className="recommendation-card-topline">
            <span className="recommendation-count">
              {String(index + 1).padStart(2, "0")}
            </span>
            {item.category && <span className="tag">{item.category}</span>}
          </div>
          <h3>{item.title || item.name || item.recommendation_id || "Recommended support"}</h3>
          <p>{item.description || "Please review this suggested next step."}</p>
          {item.reason && <p className="recommendation-reason">{item.reason}</p>}
          {item.duration_minutes && (
            <span className="recommendation-duration">
              About {item.duration_minutes} minutes
            </span>
          )}
        </article>
      ))}
    </div>
  );
}


const YOGA_MEDIA = {
  POSE_BALASANA: { image: "balasana.jpg", videoTitle: "Balasana (Child's Pose) — gentle demonstration", videoUrl: "https://www.youtube.com/results?search_query=Balasana+Child%27s+Pose+beginner+demonstration" },
  POSE_TADASANA: { image: "tadasana.jpg", videoTitle: "Tadasana (Mountain Pose) — alignment demonstration", videoUrl: "https://www.youtube.com/results?search_query=Tadasana+Mountain+Pose+beginner+demonstration" },
  POSE_SEATED_SIDE_STRETCH: { image: "seated-side-stretch.jpg", videoTitle: "Seated side stretch — gentle chair demonstration", videoUrl: "https://www.youtube.com/results?search_query=gentle+seated+side+stretch+chair+yoga+demonstration" },
  POSE_VIPARITA_LEGS_WALL: { image: "legs-up-chair.jpg", videoTitle: "Supported legs-up rest — chair variation", videoUrl: "https://www.youtube.com/results?search_query=supported+legs+on+chair+restorative+yoga+demonstration" },
  BREATH_NATURAL_AWARENESS: { image: "natural-breath.jpg", videoTitle: "Natural breath awareness — guided practice", videoUrl: "https://www.youtube.com/results?search_query=natural+breath+awareness+beginner+guided+practice" },
  BREATH_GENTLE_COUNT: { image: "counted-exhalation.jpg", videoTitle: "Gentle counted exhalation — no breath holds", videoUrl: "https://www.youtube.com/results?search_query=gentle+counted+exhalation+breathing+practice+no+breath+holds" },
  SESSION_STUDY_RESET_5: { image: "study-reset.jpg", videoTitle: "5-minute gentle study break stretch", videoUrl: "https://www.youtube.com/results?search_query=5+minute+gentle+seated+standing+study+break+yoga" },
  SESSION_GENTLE_UNWIND_10: { image: "gentle-unwind.jpg", videoId: "6bq2uUN-oSY", videoTitle: "10 Minute Morning Yoga Stretch | Gentle Yoga Practice All Levels", videoUrl: "https://www.youtube.com/watch?v=6bq2uUN-oSY" },
  SESSION_EVENING_REST_15: { image: "evening-rest.jpg", videoId: "OfU56KeDnrY", videoTitle: "15-Min Gentle Cool Down Yoga | Full Body Relaxation & Stress Relief", videoUrl: "https://www.youtube.com/watch?v=OfU56KeDnrY" },
  SESSION_MINDFUL_MOVEMENT_10: { image: "mindful-movement.jpg", videoTitle: "10-minute mindful gentle movement sequence", videoUrl: "https://www.youtube.com/results?search_query=10+minute+mindful+gentle+yoga+movement+beginner" },
};

function YogaActivityIllustration({ kind }) {
  const isPose = kind === "pose";
  const isBreathing = kind === "breathing";
  return (
    <svg className={`yoga-illustration yoga-illustration-${kind || "activity"}`} viewBox="0 0 320 176" role="img" aria-label={isPose ? "Illustration of a gentle yoga pose" : isBreathing ? "Illustration representing mindful breathing" : "Illustration representing a gentle yoga session"}>
      <circle cx="254" cy="36" r="24" fill="currentColor" opacity=".12" />
      <path d="M25 145 C90 132 230 157 295 140" fill="none" stroke="currentColor" strokeWidth="2" opacity=".24" />
      {isBreathing ? (
        <g fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round">
          <path d="M83 74 C112 47 140 47 160 74 C180 101 208 101 237 74" />
          <path d="M83 98 C112 71 140 71 160 98 C180 125 208 125 237 98" opacity=".65" />
          <path d="M83 122 C112 95 140 95 160 122 C180 149 208 149 237 122" opacity=".35" />
        </g>
      ) : (
        <g fill="none" stroke="currentColor" strokeWidth="7" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="160" cy="34" r="12" fill="currentColor" stroke="none" />
          {isPose ? <><path d="M160 50 L160 91 L125 111 L95 111" /><path d="M160 66 L195 84 L220 84" /><path d="M160 91 L138 127 L111 137" /><path d="M160 91 L184 127 L211 137" /></> : <><path d="M160 50 L160 94" /><path d="M160 62 L125 80 L103 66" /><path d="M160 62 L195 80 L217 66" /><path d="M160 94 L132 126 L112 137" /><path d="M160 94 L188 126 L208 137" /></>}
        </g>
      )}
    </svg>
  );
}

function YogaRecommendations({ token, assessmentId }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState({});
  const [saved, setSaved] = useState({});

  useEffect(() => {
    let active = true;
    apiRequest("/api/yoga/recommendations", {}, token)
      .then((value) => { if (active) setData(value); })
      .catch((err) => { if (active) setError(err.message); });
    return () => { active = false; };
  }, [token, assessmentId]);

  async function submitFeedback(item) {
    const value = feedback[item.activity_id] || {};
    try {
      await apiRequest("/api/yoga/feedback", {
        method: "POST",
        body: JSON.stringify({
          assessment_id: assessmentId, activity_id: item.activity_id,
          completed: Boolean(value.completed), comfort_rating: Number(value.comfort || 3),
          helpfulness_rating: Number(value.helpfulness || 3),
          would_repeat: Boolean(value.repeat),
        }),
      }, token);
      setSaved((previous) => ({ ...previous, [item.activity_id]: true }));
    } catch (err) { setError(err.message); }
  }

  if (error) return <section className="recommendation-section"><div className="notice-card"><strong>Yoga recommendations unavailable</strong><p>{error}</p></div></section>;
  if (!data) return <section className="recommendation-section"><p className="muted">Preparing your yoga suggestions...</p></section>;
  if (!data.recommendations?.length) return <section className="recommendation-section"><div className="notice-card"><strong>Yoga suggestions</strong><p>{data.message || "No yoga activities are available for this assessment."}</p></div></section>;

  return (
    <section className="recommendation-section yoga-section">
      <div className="yoga-intro">
        <div>
          <span className="section-kicker">PERSONALIZED WELLNESS</span>
          <h2>Your yoga space</h2>
          <p className="muted">Gentle practices selected around your assessment preferences. Choose what feels comfortable today — these are optional wellness activities, not treatment.</p>
        </div>
        <div className="yoga-intro-mark" aria-hidden="true">✦</div>
      </div>
      <div className="yoga-grid">
        {data.recommendations.map((item) => (
          <article className={`yoga-card yoga-card-${item.kind || "activity"}`} key={item.activity_id}>
            <div className="yoga-card-art">
              <img
                className="yoga-card-thumbnail"
                src={`/yoga/${YOGA_MEDIA[item.activity_id]?.image || "balasana.jpg"}`}
                alt={`Illustration demonstrating ${item.name}`}
                loading="lazy"
                onError={(event) => {
                  event.currentTarget.style.display = "none";
                  const fallback = event.currentTarget.nextElementSibling;
                  if (fallback) fallback.style.display = "block";
                }}
              />
              <div className="yoga-image-fallback" style={{ display: "none" }}>
                <YogaActivityIllustration kind={item.kind} />
              </div>
            </div>
            <div className="yoga-card-content">
              <div className="yoga-card-meta">
                <span className="yoga-kind">{item.kind === "pose" ? "Individual pose" : item.kind === "session" ? "Complete session" : "Breathing practice"}</span>
                <span className="yoga-time">{item.duration_minutes} min <span aria-hidden="true">·</span> {item.difficulty}</span>
              </div>
              <h3>{item.name}</h3>
              <p className="yoga-description">{item.description}</p>
              <div className="yoga-match"><span aria-hidden="true">✦</span><p>{item.reason}</p></div>
              <div className="yoga-video-link">
                <span className="yoga-video-icon" aria-hidden="true">▶</span>
                <div>
                  <strong>{YOGA_MEDIA[item.activity_id]?.videoTitle || "Find a guided demonstration"}</strong>
                  <a
                    href={YOGA_MEDIA[item.activity_id]?.videoUrl || `https://www.youtube.com/results?search_query=${encodeURIComponent(`${item.name} gentle beginner yoga demonstration`)}`}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {YOGA_MEDIA[item.activity_id] ? "Watch on YouTube" : "Search YouTube demonstrations"} ↗
                  </a>
                </div>
              </div>
              <details className="yoga-details">
                <summary>Instructions & precautions <span aria-hidden="true">＋</span></summary>
                <div className="yoga-detail-body">
                  <ol>{item.steps.map((step, i) => <li key={i}>{step}</li>)}</ol>
                  <div className="yoga-safety-note"><strong>Modifications</strong><p>{item.modifications.join(" ")}</p></div>
                  <div className="yoga-safety-note"><strong>Precautions</strong><p>{item.precautions.join(" ")}</p></div>
                </div>
              </details>
              <div className="yoga-feedback">
                <div className="yoga-feedback-heading">
                  <strong>Your feedback</strong>
                  <span>Helps improve future suggestions</span>
                </div>
                <label className="yoga-check">
                  <input type="checkbox" checked={Boolean(feedback[item.activity_id]?.completed)} onChange={(e) => setFeedback((prev) => ({ ...prev, [item.activity_id]: { ...prev[item.activity_id], completed: e.target.checked } }))}/>
                  <span>I completed this activity</span>
                </label>
                <div className="yoga-feedback-fields">
                  <label>Comfort
                    <select value={feedback[item.activity_id]?.comfort || "3"} onChange={(e) => setFeedback((prev) => ({ ...prev, [item.activity_id]: { ...prev[item.activity_id], comfort: e.target.value } }))}><option value="1">1 — Uncomfortable</option><option value="2">2 — Slightly uncomfortable</option><option value="3">3 — Okay</option><option value="4">4 — Comfortable</option><option value="5">5 — Very comfortable</option></select>
                  </label>
                  <label>How helpful was it?
                    <select value={feedback[item.activity_id]?.helpfulness || "3"} onChange={(e) => setFeedback((prev) => ({ ...prev, [item.activity_id]: { ...prev[item.activity_id], helpfulness: e.target.value } }))}><option value="1">1 — Not helpful</option><option value="2">2 — A little</option><option value="3">3 — Somewhat</option><option value="4">4 — Helpful</option><option value="5">5 — Very helpful</option></select>
                  </label>
                </div>
                <label className="yoga-check">
                  <input type="checkbox" checked={Boolean(feedback[item.activity_id]?.repeat)} onChange={(e) => setFeedback((prev) => ({ ...prev, [item.activity_id]: { ...prev[item.activity_id], repeat: e.target.checked } }))}/>
                  <span>I would try this again</span>
                </label>
                <button type="button" className="yoga-submit" onClick={() => submitFeedback(item)} disabled={Boolean(saved[item.activity_id])}>{saved[item.activity_id] ? "✓ Feedback saved" : "Submit feedback"}</button>
              </div>
            </div>
          </article>
        ))}
      </div>
      <p className="ml-disclaimer">Relevance scores are rule-based matching scores, not effectiveness percentages. Yoga instructions and safety notes require qualified instructor review before real-world use. Stop any movement that causes pain, dizziness or discomfort.</p>
    </section>
  );
}

function Results({ result, onRestart, onLogout, token, onShowHelp, onShowJournal, onShowProgress, onShowQuickReset }) {
  const recommendationResult = result?.recommendation_result || {};
  const recommendations = recommendationResult.recommendations || [];
  const mandatoryGuidance = recommendationResult.mandatory_safety_guidance || [];
  const mandatoryIds = new Set(
    mandatoryGuidance.map((item) => item.recommendation_id).filter(Boolean)
  );
  const optionalRecommendations = recommendations.filter(
    (item) => !item.recommendation_id || !mandatoryIds.has(item.recommendation_id)
  );
  const safety = result?.safety_assessment || {};
  const mlProfile = result?.emotional_profile?.ml_cluster_profile;

  const urgent =
    safety.urgent_support_required === true ||
    safety.support_level === "urgent_support";

  const followUp =
    !urgent && safety.requires_safety_follow_up === true;

  const safetyUndetermined =
    !urgent &&
    !followUp &&
    safety.support_level === "undetermined";

  const routineSuspended =
    recommendationResult.routine_activities_suspended === true;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="wordmark" href="#results">
          <span className="brand-mark small">N</span> NeuroTune
        </a>
        <div className="topbar-right">
          <button type="button" className="text-button" onClick={onShowJournal}>Mood Journal</button>
          <button type="button" className="text-button" onClick={onShowProgress}>My Progress</button>
          <button type="button" className="text-button" onClick={onShowQuickReset}>Quick Reset</button>
          <button type="button" className="text-button" onClick={onShowHelp}>Get Help</button>
          <button className="text-button" onClick={onLogout}>Sign out</button>
        </div>
      </header>

      <main className="results-wrap" id="results">
        <p className="eyebrow">YOUR CHECK-IN RESULTS</p>
        <h1>Your results are ready.</h1>
        <p className="muted results-intro">
          These prototype results can help organize your next steps. They are
          not a clinical diagnosis or a substitute for professional assessment.
        </p>

        {(urgent || followUp || safetyUndetermined) && (
          <section
            className={`safety-priority-card${urgent ? " safety-urgent" : ""}`}
            aria-live="polite"
          >
            <span className="section-kicker">
              {urgent ? "URGENT HUMAN SUPPORT" : "SAFETY FOLLOW-UP"}
            </span>
            <h2>
              {urgent
                ? "Please seek immediate in-person support"
                : followUp
                  ? "Please connect with a qualified support person"
                  : "Your safety assessment is incomplete"}
            </h2>
            <p>{safety.user_facing_guidance}</p>
            {urgent && (
              <p className="safety-extra">
                If you may act on thoughts of self-harm or cannot stay safe
                right now, contact local emergency services or go to the
                nearest emergency department.
              </p>
            )}
            {followUp && (
              <p className="safety-extra">
                The screening result does not establish whether you are in
                immediate danger. A qualified person should clarify your
                immediate safety promptly.
              </p>
            )}
          </section>
        )}

        {mandatoryGuidance.length > 0 && (
          <section className="recommendation-section mandatory-section">
            <div className="section-heading">
              <span className="section-kicker">PRIORITY SUPPORT</span>
              <h2>Important next steps</h2>
              <p className="muted">
                These steps are required by the safety and support assessment;
                they are not optional wellbeing activities.
              </p>
            </div>
            <RecommendationCards items={mandatoryGuidance} mandatory />
          </section>
        )}

        {routineSuspended ? (
          <section className="routine-suspended-card">
            <h2>Routine activities are paused</h2>
            <p>
              Focus on the human support guidance above. Routine wellbeing
              activities are not being recommended for this result.
            </p>
          </section>
        ) : optionalRecommendations.length > 0 ? (
          <section className="recommendation-section">
            <div className="section-heading">
              <span className="section-kicker">OPTIONAL WELLBEING</span>
              <h2>Activities you may find helpful</h2>
              <p className="muted">
                These are optional suggestions, not treatment or a replacement
                for human support.
              </p>
            </div>
            <RecommendationCards items={optionalRecommendations} />
          </section>
        ) : (
          <div className="notice-card">
            <strong>No optional activities were returned</strong>
            <p>
              Review the support guidance above. You can also speak with a
              qualified professional or trusted person.
            </p>
          </div>
        )}

        {mlProfile?.status === "complete" && (
          <section className="ml-profile-card">
            <span className="section-kicker">EXPLORATORY MACHINE-LEARNING PROFILE</span>
            <h2>{mlProfile.profile_label}</h2>
            <p>{mlProfile.description}</p>
            <div className="ml-profile-meta">
              <span>Cluster {mlProfile.cluster_id}</span>
              <span>K-means | Model v{mlProfile.model_version}</span>
              <span>{mlProfile.feature_space}</span>
            </div>
            <p className="ml-disclaimer">{mlProfile.disclaimer}</p>
          </section>
        )}

        {mlProfile?.status === "not_applicable" && (
          <div className="notice-card">
            <strong>Exploratory profile not available</strong>
            <p>{mlProfile.reason}</p>
          </div>
        )}

        {mlProfile?.status === "unavailable" && (
          <div className="notice-card">
            <strong>Exploratory profile temporarily unavailable</strong>
            <p>{mlProfile.reason}</p>
            {mlProfile.disclaimer && (
              <p className="ml-disclaimer">{mlProfile.disclaimer}</p>
            )}
          </div>
        )}

        {!routineSuspended && !urgent && !followUp && !safetyUndetermined && (
          <YogaRecommendations token={token} assessmentId={result?.assessment_id} />
        )}

        <div className="results-disclaimer">
          NeuroTune is a student wellbeing prototype, not a diagnostic service.
          The exploratory cluster is not a diagnosis, clinical risk score, or
          treatment decision. Safety guidance and qualified human support take
          precedence over all automated outputs.
        </div>

        <div className="submit-row results-actions">
          <button className="secondary-button" onClick={onRestart}>
            Start a new check-in
          </button>
        </div>
      </main>
      <footer className="site-footer">
        NeuroTune | Student well-being prototype | Not a diagnostic service
      </footer>
    </div>
  );
}


const MOOD_OPTIONS = [
  { value: "Very happy", emoji: "😄", label: "Very happy" },
  { value: "Good", emoji: "🙂", label: "Good" },
  { value: "Okay", emoji: "😐", label: "Okay" },
  { value: "Low", emoji: "😔", label: "Low" },
  { value: "Very low", emoji: "😞", label: "Very low" },
];


const MOOD_SCORES = {
  "Very happy": 5,
  "Good": 4,
  "Okay": 3,
  "Low": 2,
  "Very low": 1,
};

function localDateKey(date) {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  return `${year}-${month}-${day}`;
}



const QUICK_RESET_SENSES = [
  { id: "see", label: "Name 5 things you can see", hint: "Notice colours, shapes, light and details around you." },
  { id: "feel", label: "Notice 4 things you can feel", hint: "For example, your feet on the floor or your hands resting." },
  { id: "hear", label: "Listen for 3 things you can hear", hint: "Include sounds nearby or in the distance." },
  { id: "smell", label: "Notice 2 things you can smell", hint: "If you cannot smell anything, simply skip this one." },
  { id: "taste", label: "Notice 1 thing you can taste", hint: "Or notice the feeling of your breath in your mouth." },
];

function QuickResetPage({ token, onBack, onLogout }) {
  const [step, setStep] = useState("checkin");
  const [beforeMood, setBeforeMood] = useState("");
  const [beforeStress, setBeforeStress] = useState(3);
  const [afterMood, setAfterMood] = useState("");
  const [afterStress, setAfterStress] = useState(3);
  const [seconds, setSeconds] = useState(60);
  const [checkedSenses, setCheckedSenses] = useState([]);
  const [startedAt, setStartedAt] = useState(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    if (step !== "breathing" && step !== "grounding") return undefined;
    if (seconds <= 0) return undefined;
    const timer = window.setInterval(() => {
      setSeconds((current) => Math.max(0, current - 1));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [step, seconds]);

  function beginReset() {
    if (!beforeMood) {
      setError("Choose your mood before starting.");
      return;
    }
    setError("");
    setStartedAt(Date.now());
    setSeconds(60);
    setStep("breathing");
  }

  function continueToGrounding() {
    setSeconds(60);
    setStep("grounding");
  }

  async function saveSession() {
    if (!afterMood) {
      setError("Choose how you feel now to finish your check-in.");
      return;
    }
    setSaving(true);
    setError("");
    const duration = startedAt ? Math.min(600, Math.max(0, Math.round((Date.now() - startedAt) / 1000))) : 0;
    try {
      await apiRequest("/api/quick-reset/sessions", {
        method: "POST",
        body: JSON.stringify({
          before_mood: beforeMood,
          before_stress: Number(beforeStress),
          after_mood: afterMood,
          after_stress: Number(afterStress),
          duration_seconds: duration,
        }),
      }, token);
      setSaved(true);
      setStep("complete");
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  const moodOptions = [
    { value: "Very happy", emoji: "😄" },
    { value: "Good", emoji: "🙂" },
    { value: "Okay", emoji: "😐" },
    { value: "Low", emoji: "😔" },
    { value: "Very low", emoji: "😞" },
  ];

  function MoodChoices({ value, onChange }) {
    return (
      <div className="quick-mood-grid" role="group" aria-label="Choose your mood">
        {moodOptions.map((mood) => (
          <button type="button" key={mood.value}
            className={`quick-mood-choice${value === mood.value ? " selected" : ""}`}
            aria-pressed={value === mood.value} onClick={() => onChange(mood.value)}>
            <span>{mood.emoji}</span>{mood.value}
          </button>
        ))}
      </div>
    );
  }

  return (
    <div className="app-shell quick-reset-page">
      <header className="topbar">
        <a className="wordmark" href="#quick-reset" onClick={(event) => event.preventDefault()}>
          <span className="brand-mark small">N</span> NeuroTune
        </a>
        <div className="topbar-right">
          <button type="button" className="text-button" onClick={onBack}>← Back</button>
          <button type="button" className="text-button" onClick={onLogout}>Sign out</button>
        </div>
      </header>

      <main className="quick-reset-wrap" id="quick-reset">
        <div className="quick-reset-heading">
          <p className="eyebrow">A SMALL PAUSE FOR YOURSELF</p>
          <h1>Quick Reset</h1>
          <p className="muted">A short guided pause with gentle breathing and a grounding exercise. Go at your own pace.</p>
        </div>

        <div className="quick-step-track" aria-label="Quick Reset progress">
          {["checkin", "breathing", "grounding", "checkout"].map((name, index) => (
            <div className={`quick-step-dot${["checkin", "breathing", "grounding", "checkout", "complete"].indexOf(step) >= index ? " active" : ""}`} key={name}>
              <span>{index + 1}</span><small>{["Check in", "Breathe", "Ground", "Check out"][index]}</small>
            </div>
          ))}
        </div>

        {step === "checkin" && (
          <section className="quick-reset-card">
            <span className="section-kicker">STEP 1 · BEFORE YOU BEGIN</span>
            <h2>How are you feeling right now?</h2>
            <p className="muted">There is no right answer. Choose what feels closest.</p>
            <MoodChoices value={beforeMood} onChange={setBeforeMood} />
            <div className="quick-stress-control">
              <label htmlFor="quick-stress-before">How high is your stress right now?</label>
              <div className="quick-stress-labels"><span>1 · Very low</span><strong>{beforeStress}/5</strong><span>5 · Very high</span></div>
              <input id="quick-stress-before" type="range" min="1" max="5" step="1" value={beforeStress} onChange={(event) => setBeforeStress(Number(event.target.value))} />
            </div>
            <button type="button" className="primary-button" onClick={beginReset}>Start my reset →</button>
          </section>
        )}

        {step === "breathing" && (
          <section className="quick-reset-card quick-exercise-card">
            <span className="section-kicker">STEP 2 · GENTLE BREATHING</span>
            <h2>Follow a comfortable rhythm</h2>
            <p className="muted">Breathe in gently as the circle expands, then breathe out slowly as it contracts. Do not hold your breath or force a deep breath. Return to normal breathing whenever you need.</p>
            <div className="breathing-stage">
              <div className="breathing-orb"><span className="breathing-instruction">Breathe<br/>gently</span></div>
            </div>
            <div className="quick-timer">{`0:${String(seconds).padStart(2, "0")}`}</div>
            <p className="muted quick-timer-note">{seconds > 0 ? "One minute · You can stop or move on whenever you like." : "Breathing pause complete. Continue when you're ready."}</p>
            <div className="quick-actions">
              <button type="button" className="secondary-button" onClick={continueToGrounding}>Skip to grounding</button>
              <button type="button" className="primary-button" onClick={continueToGrounding}>{seconds > 0 ? "Continue" : "Next step"}</button>
            </div>
          </section>
        )}

        {step === "grounding" && (
          <section className="quick-reset-card">
            <span className="section-kicker">STEP 3 · 5–4–3–2–1 GROUNDING</span>
            <h2>Gently notice what's around you</h2>
            <p className="muted">Move through the prompts at your own pace. You do not need to complete every item.</p>
            <div className="quick-sense-list">
              {QUICK_RESET_SENSES.map((sense) => (
                <label className={`quick-sense-item${checkedSenses.includes(sense.id) ? " checked" : ""}`} key={sense.id}>
                  <input type="checkbox" checked={checkedSenses.includes(sense.id)}
                    onChange={(event) => setCheckedSenses((current) => event.target.checked ? [...current, sense.id] : current.filter((id) => id !== sense.id))} />
                  <span><strong>{sense.label}</strong><small>{sense.hint}</small></span>
                </label>
              ))}
            </div>
            <div className="quick-timer">{`0:${String(seconds).padStart(2, "0")}`}</div>
            <div className="quick-actions">
              <button type="button" className="secondary-button" onClick={() => setStep("checkout")}>Skip grounding</button>
              <button type="button" className="primary-button" onClick={() => setStep("checkout")}>Continue to check-out</button>
            </div>
          </section>
        )}

        {step === "checkout" && (
          <section className="quick-reset-card">
            <span className="section-kicker">STEP 4 · AFTER YOUR RESET</span>
            <h2>How are you feeling now?</h2>
            <p className="muted">Your response may be the same or different. Both are okay.</p>
            <MoodChoices value={afterMood} onChange={setAfterMood} />
            <div className="quick-stress-control">
              <label htmlFor="quick-stress-after">How high is your stress now?</label>
              <div className="quick-stress-labels"><span>1 · Very low</span><strong>{afterStress}/5</strong><span>5 · Very high</span></div>
              <input id="quick-stress-after" type="range" min="1" max="5" step="1" value={afterStress} onChange={(event) => setAfterStress(Number(event.target.value))} />
            </div>
            {error && <div className="error-message" role="alert">{error}</div>}
            <button type="button" className="primary-button" onClick={saveSession} disabled={saving}>{saving ? "Saving your session..." : "Save my check-in"}</button>
          </section>
        )}

        {step === "complete" && (
          <section className="quick-reset-card quick-complete-card">
            <div className="quick-complete-icon">✓</div>
            <span className="section-kicker">SESSION SAVED</span>
            <h2>Thank you for taking a pause.</h2>
            <p className="muted">Your self-reported check-in has been saved privately to your account.</p>
            <div className="quick-comparison">
              <div><small>Before</small><strong>{beforeMood}</strong><span>Stress: {beforeStress}/5</span></div>
              <div className="quick-comparison-arrow">→</div>
              <div><small>After</small><strong>{afterMood}</strong><span>Stress: {afterStress}/5</span></div>
            </div>
            <p className="quick-result-note">
              {afterStress < beforeStress ? "You reported a lower stress level after this session." : afterStress > beforeStress ? "You reported a higher stress level after this session. That's okay; a short exercise does not work the same way for everyone." : "You reported the same stress level after this session. That's okay; there is no expected result."}
            </p>
            <div className="quick-actions">
              <button type="button" className="secondary-button" onClick={onBack}>Back to NeuroTune</button>
              <button type="button" className="primary-button" onClick={() => {
                setStep("checkin"); setBeforeMood(""); setBeforeStress(3); setAfterMood("");
                setAfterStress(3); setSeconds(60); setCheckedSenses([]); setStartedAt(null);
                setSaved(false); setError("");
              }}>Start another reset</button>
            </div>
          </section>
        )}

        {error && step !== "checkout" && <div className="error-message" role="alert">{error}</div>}
        <p className="quick-reset-disclaimer">Quick Reset is an optional self-care exercise, not treatment or crisis support. Stop if you feel dizzy, uncomfortable or distressed. If you need urgent help, use Get Help or contact emergency services.</p>
      </main>
      <footer className="site-footer">NeuroTune · Student well-being prototype</footer>
    </div>
  );
}

function FeedbackDashboard({ token, onBack, onLogout }) {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    apiRequest("/api/yoga/feedback", {}, token)
      .then((data) => {
        if (active) setRecords(Array.isArray(data) ? data : []);
      })
      .catch((err) => {
        if (active) setError(err.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => { active = false; };
  }, [token]);

  const summary = useMemo(() => {
    const total = records.length;
    const average = (field) => total
      ? (records.reduce((sum, item) => sum + Number(item[field] || 0), 0) / total).toFixed(1)
      : "—";
    const completed = records.filter((item) => item.completed).length;
    const repeatCount = records.filter((item) => item.would_repeat).length;
    return {
      total,
      completed,
      comfort: average("comfort_rating"),
      helpfulness: average("helpfulness_rating"),
      repeatRate: total ? `${Math.round((repeatCount / total) * 100)}%` : "—",
    };
  }, [records]);

  function formatActivity(activityId) {
    return String(activityId || "Yoga activity")
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  return (
    <div className="app-shell progress-page">
      <header className="topbar">
        <a className="wordmark" href="#progress"><span className="brand-mark small">N</span> NeuroTune</a>
        <div className="topbar-right">
          <button type="button" className="text-button" onClick={onBack}>← Back</button>
          <button type="button" className="text-button" onClick={onLogout}>Sign out</button>
        </div>
      </header>
      <main className="progress-wrap" id="progress">
        <div className="page-intro">
          <p className="eyebrow">YOUR WELLNESS ACTIVITY HISTORY</p>
          <h1>Feedback &amp; progress</h1>
          <p className="muted">A personal summary of the yoga activities you have rated. These numbers reflect your own feedback, not clinical outcomes.</p>
        </div>

        {error && <div className="error-message" role="alert">{error}</div>}

        <section className="progress-summary-grid" aria-label="Feedback summary">
          <article className="progress-stat-card">
            <span className="progress-stat-icon">✓</span>
            <p>Completed feedback entries</p>
            <strong>{loading ? "…" : summary.completed}</strong>
            <small>of {summary.total} feedback entries</small>
          </article>
          <article className="progress-stat-card">
            <span className="progress-stat-icon">♡</span>
            <p>Average comfort</p>
            <strong>{loading ? "…" : summary.comfort}<small>/5</small></strong>
            <small>Your comfort ratings</small>
          </article>
          <article className="progress-stat-card">
            <span className="progress-stat-icon">✦</span>
            <p>Average helpfulness</p>
            <strong>{loading ? "…" : summary.helpfulness}<small>/5</small></strong>
            <small>Your helpfulness ratings</small>
          </article>
          <article className="progress-stat-card">
            <span className="progress-stat-icon">↻</span>
            <p>Would try again</p>
            <strong>{loading ? "…" : summary.repeatRate}</strong>
            <small>Of submitted feedback entries</small>
          </article>
        </section>

        <section className="progress-history-section">
          <div className="section-heading">
            <span className="section-kicker">YOUR SAVED RESPONSES</span>
            <h2>Feedback history</h2>
            <p className="muted">Your most recent feedback appears first.</p>
          </div>
          {loading ? (
            <p className="muted">Loading your feedback...</p>
          ) : records.length === 0 ? (
            <div className="progress-empty">
              <span aria-hidden="true">✧</span>
              <h3>Your progress starts with feedback</h3>
              <p>After trying a suggested yoga activity, submit its feedback. Your saved responses will appear here.</p>
            </div>
          ) : (
            <div className="progress-history-list">
              {records.map((item) => (
                <article className="progress-history-card" key={item.id}>
                  <div className="progress-history-top">
                    <div>
                      <span className="section-kicker">YOGA ACTIVITY</span>
                      <h3>{formatActivity(item.activity_id)}</h3>
                    </div>
                    <time>{item.created_at ? new Date(item.created_at).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "Date unavailable"}</time>
                  </div>
                  <div className="progress-history-tags">
                    <span className={item.completed ? "progress-tag positive" : "progress-tag"}>{item.completed ? "Completed" : "Not completed"}</span>
                    <span className="progress-tag">Comfort: {item.comfort_rating}/5</span>
                    <span className="progress-tag">Helpful: {item.helpfulness_rating}/5</span>
                    <span className="progress-tag">{item.would_repeat ? "Would repeat" : "Would not repeat"}</span>
                  </div>
                  {item.comments && <p className="progress-comment">{item.comments}</p>}
                  <small className="progress-assessment-id">Assessment #{item.assessment_id}</small>
                </article>
              ))}
            </div>
          )}
        </section>
        <p className="progress-disclaimer">This dashboard summarizes self-reported activity feedback only. It does not measure recovery, diagnose a condition, or establish that an activity is clinically effective.</p>
      </main>
      <footer className="site-footer">NeuroTune · Student well-being prototype</footer>
    </div>
  );
}


function MoodInsights({ entries }) {
  const entryByDate = new Map(entries.map((entry) => [entry.entry_date, entry]));
  const today = new Date();

  const lastSevenDays = Array.from({ length: 7 }, (_, index) => {
    const date = new Date(today);
    date.setDate(today.getDate() - (6 - index));
    const key = localDateKey(date);
    return {
      key,
      day: date.toLocaleDateString(undefined, { weekday: "short" }),
      entry: entryByDate.get(key) || null,
    };
  });

  const lastThirtyDays = Array.from({ length: 30 }, (_, index) => {
    const date = new Date(today);
    date.setDate(today.getDate() - (29 - index));
    const key = localDateKey(date);
    return { key, date, entry: entryByDate.get(key) || null };
  });

  const counts = MOOD_OPTIONS.map((option) => ({
    ...option,
    count: entries.filter((entry) => entry.mood === option.value).length,
  }));
  const maxCount = Math.max(1, ...counts.map((item) => item.count));
  const recordedDays = entries.length;
  const recentEntries = lastSevenDays.filter((item) => item.entry);
  const averageRecentMood = recentEntries.length
    ? recentEntries.reduce((sum, item) => sum + (MOOD_SCORES[item.entry.mood] || 0), 0) / recentEntries.length
    : null;

  return (
    <section className="mood-insights" aria-labelledby="mood-insights-title">
      <div className="mood-insights-heading">
        <div>
          <span className="section-kicker">YOUR JOURNAL AT A GLANCE</span>
          <h2 id="mood-insights-title">Mood insights</h2>
          <p className="muted">A visual summary of the moods you have recorded. It does not diagnose or explain why you felt a certain way.</p>
        </div>
        <div className="mood-total">
          <strong>{recordedDays}</strong>
          <span>{recordedDays === 1 ? "entry saved" : "entries saved"}</span>
        </div>
      </div>

      {recordedDays === 0 ? (
        <div className="mood-insights-empty">
          Save a journal entry to start seeing your mood patterns here.
        </div>
      ) : (
        <>
          <div className="mood-insights-grid">
            <article className="mood-insight-card mood-week-card">
              <div className="mood-insight-card-heading">
                <div><span className="section-kicker">LAST 7 DAYS</span><h3>Weekly mood trend</h3></div>
                <span className="mood-insight-caption">{recentEntries.length} of 7 days recorded</span>
              </div>
              <div className="mood-week-chart">
                {lastSevenDays.map(({ key, day, entry }) => {
                  const option = MOOD_OPTIONS.find((item) => item.value === entry?.mood);
                  const score = MOOD_SCORES[entry?.mood] || 0;
                  return (
                    <div className="mood-week-column" key={key} title={entry ? `${day}: ${entry.mood}` : `${day}: no entry`}>
                      <div className="mood-week-bar-area">
                        {entry ? (
                          <div className={`mood-week-bar mood-score-${score}`}>
                            <span>{option?.emoji}</span>
                          </div>
                        ) : <div className="mood-week-no-entry">—</div>}
                      </div>
                      <span className="mood-week-day">{day}</span>
                    </div>
                  );
                })}
              </div>
              <p className="mood-insight-footnote">
                {averageRecentMood === null
                  ? "No entries recorded in the last 7 days."
                  : `Average recorded mood level: ${averageRecentMood.toFixed(1)} / 5. This is a simple summary, not a clinical score.`}
              </p>
            </article>

            <article className="mood-insight-card mood-distribution-card">
              <div className="mood-insight-card-heading">
                <div><span className="section-kicker">ALL ENTRIES</span><h3>Mood distribution</h3></div>
              </div>
              <div className="mood-distribution-list">
                {counts.map((item) => (
                  <div className="mood-distribution-row" key={item.value}>
                    <span className="mood-distribution-label"><span>{item.emoji}</span>{item.label}</span>
                    <div className="mood-distribution-track" aria-label={`${item.count} ${item.label} entries`}>
                      <div style={{ width: `${(item.count / maxCount) * 100}%` }} />
                    </div>
                    <strong>{item.count}</strong>
                  </div>
                ))}
              </div>
            </article>
          </div>

          <article className="mood-insight-card mood-calendar-card">
            <div className="mood-insight-card-heading">
              <div><span className="section-kicker">LAST 30 DAYS</span><h3>Mood calendar</h3></div>
              <span className="mood-insight-caption">Each square represents one day</span>
            </div>
            <div className="mood-calendar-grid">
              {lastThirtyDays.map(({ key, date, entry }) => {
                const option = MOOD_OPTIONS.find((item) => item.value === entry?.mood);
                const score = MOOD_SCORES[entry?.mood] || 0;
                return (
                  <div
                    key={key}
                    className={`mood-calendar-day${entry ? ` mood-calendar-score-${score}` : " mood-calendar-empty"}`}
                    title={`${date.toLocaleDateString(undefined, { day: "numeric", month: "short" })}: ${entry?.mood || "No entry"}`}
                    aria-label={`${key}: ${entry?.mood || "No entry"}`}
                  >
                    {entry ? option?.emoji : ""}
                  </div>
                );
              })}
            </div>
            <div className="mood-calendar-legend">
              <span>No entry</span>
              {MOOD_OPTIONS.map((item) => <span key={item.value}>{item.emoji} {item.label}</span>)}
            </div>
          </article>

          <p className="mood-insight-reflection">
            You have recorded {recordedDays} {recordedDays === 1 ? "day" : "days"} in your journal. Consider adding a short note about what was happening on days you want to remember.
          </p>
        </>
      )}
    </section>
  );
}

function FacialExpressionCheckIn({ onClose }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const humanRef = useRef(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [loadingModel, setLoadingModel] = useState(false);
  const [analysing, setAnalysing] = useState(false);
  const [estimate, setEstimate] = useState(null);
  const [cameraError, setCameraError] = useState("");

  function stopCamera() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraReady(false);
  }

  useEffect(() => () => {
    if (streamRef.current) streamRef.current.getTracks().forEach((track) => track.stop());
  }, []);

  // The video element is rendered only after cameraReady becomes true.
  // Attach the stream after that render; attaching it earlier silently fails.
  useEffect(() => {
    if (!cameraReady || !videoRef.current || !streamRef.current) return;
    const video = videoRef.current;
    video.srcObject = streamRef.current;
    video.play().catch((err) => {
      setCameraError(err?.message || "The camera preview could not start. Check browser camera permission and try again.");
      setCameraReady(false);
    });
  }, [cameraReady]);

  async function startCamera() {
    setCameraError("");
    setEstimate(null);
    setLoadingModel(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires HTTPS or localhost and a supported browser.");
      }
      const HumanModule = await import("@vladmandic/human");
      const Human = HumanModule.default || HumanModule.Human || HumanModule;
      if (!humanRef.current) {
        humanRef.current = new Human({
          backend: "webgl",
          modelBasePath: "https://vladmandic.github.io/human-models/models/",
          face: {
            enabled: true,
            detector: { enabled: true, maxDetected: 1, rotation: false },
            mesh: { enabled: false },
            iris: { enabled: false },
            description: { enabled: false },
            emotion: { enabled: true, minConfidence: 0.01 },
            antispoof: { enabled: false },
            liveness: { enabled: false },
          },
          body: { enabled: false },
          hand: { enabled: false },
          object: { enabled: false },
        });
        await humanRef.current.load();
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      });
      streamRef.current = stream;
      // The video node mounts when cameraReady changes; the effect above
      // attaches the stream once the node exists.
      setCameraReady(true);
    } catch (err) {
      stopCamera();
      setCameraError(err?.message || "Unable to start the camera or load the expression model.");
    } finally {
      setLoadingModel(false);
    }
  }

  async function analyseExpression() {
    if (!videoRef.current || !humanRef.current) return;
    setAnalysing(true);
    setCameraError("");
    setEstimate(null);
    try {
      const result = await humanRef.current.detect(videoRef.current);
      const face = result?.face?.[0];
      const ranked = [...(face?.emotion || [])].sort((a, b) => b.score - a.score);
      if (!ranked.length) {
        setCameraError("No clear face or expression estimate was found. Try better lighting and face the camera directly.");
        return;
      }
      setEstimate({ label: ranked[0].emotion, score: ranked[0].score });
    } catch (err) {
      setCameraError(err?.message || "The expression estimate could not be completed. Please try again.");
    } finally {
      setAnalysing(false);
    }
  }

  function closePanel() {
    stopCamera();
    onClose();
  }

  const expressionLabels = {
    happy: "Happy expression", sad: "Sad expression", angry: "Angry expression",
    disgust: "Disgust expression", fear: "Fearful expression", surprise: "Surprised expression",
    neutral: "Neutral expression",
  };

  return (
    <section className="journal-expression-panel" aria-label="AI facial expression estimate">
      <div className="journal-expression-heading">
        <div><span className="section-kicker">OPTIONAL AI CHECK-IN</span><h3>Facial-expression estimate</h3></div>
        <button type="button" className="text-button" onClick={closePanel}>Close</button>
      </div>
      <p className="muted">The model estimates visible facial patterns, not your real feelings. Your camera image is processed in this browser and is not sent to NeuroTune or saved.</p>
      {!cameraReady ? (
        <button type="button" className="secondary-button" onClick={startCamera} disabled={loadingModel}>
          {loadingModel ? "Loading AI model and camera..." : "Allow camera and start"}
        </button>
      ) : (
        <>
          <video ref={videoRef} className="journal-expression-video" autoPlay muted playsInline />
          <div className="journal-expression-actions">
            <button type="button" className="primary-button" onClick={analyseExpression} disabled={analysing}>
              {analysing ? "Analysing..." : "Estimate expression"}
            </button>
            <button type="button" className="secondary-button" onClick={stopCamera}>Turn camera off</button>
          </div>
        </>
      )}
      {estimate && (
        <div className="journal-expression-result" role="status">
          <strong>{expressionLabels[estimate.label] || estimate.label}</strong>
          <span>Model score: {Math.round(estimate.score * 100)}%</span>
          <p>This score reflects the model's classification, not how accurately it knows your feelings. Choose your journal mood yourself below.</p>
        </div>
      )}
      {cameraError && <p className="error-message" role="alert">{cameraError}</p>}
      <p className="journal-expression-note">You can skip this at any time. The estimate is not saved to your journal.</p>
    </section>
  );
}

function JournalPage({ token, onBack, onLogout, onShowProgress, onShowQuickReset }) {
  const [mood, setMood] = useState("");
  const [note, setNote] = useState("");
  const [entries, setEntries] = useState([]);
  const [todayEntry, setTodayEntry] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [showExpressionCheckIn, setShowExpressionCheckIn] = useState(false);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiRequest("/api/journal/today", {}, token),
      apiRequest("/api/journal", {}, token),
    ]).then(([today, history]) => {
      if (!active) return;
      setTodayEntry(today);
      setMood(today?.mood || "");
      setNote(today?.note || "");
      setEntries(Array.isArray(history) ? history : []);
    }).catch((err) => {
      if (active) setError(err.message);
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [token]);

  async function saveEntry(event) {
    event.preventDefault();
    setError("");
    setMessage("");
    if (!mood) {
      setError("Please choose how you feel today.");
      return;
    }
    setSaving(true);
    try {
      const saved = await apiRequest("/api/journal/today", {
        method: "PUT",
        body: JSON.stringify({ mood, note }),
      }, token);
      setTodayEntry(saved);
      setEntries((previous) => [
        saved,
        ...previous.filter((entry) => entry.entry_date !== saved.entry_date),
      ].sort((a, b) => b.entry_date.localeCompare(a.entry_date)));
      setMessage("Your entry has been saved.");
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="app-shell journal-page">
      <header className="topbar">
        <a className="wordmark" href="#journal"><span className="brand-mark small">N</span> NeuroTune</a>
        <div className="topbar-right">
          <button type="button" className="text-button" onClick={onBack}>← Back</button>
          <button type="button" className="text-button" onClick={onShowProgress}>My Progress</button>
          <button type="button" className="text-button" onClick={onShowQuickReset}>Quick Reset</button>
          <button type="button" className="text-button" onClick={onLogout}>Sign out</button>
        </div>
      </header>
      <main className="journal-wrap" id="journal">
        <div className="journal-heading">
          <p className="eyebrow">A PRIVATE SPACE FOR YOU</p>
          <h1>Daily mood journal</h1>
          <p className="muted">A quick check-in can help you notice how your days are going. There’s no right or wrong answer.</p>
        </div>
        <section className="journal-compose-card">
          <div className="journal-card-heading">
            <div><span className="section-kicker">TODAY’S CHECK-IN</span><h2>How are you feeling today?</h2></div>
            <span className="journal-date">{new Date().toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" })}</span>
          </div>
          <div className="journal-expression-launch">
            <button type="button" className="secondary-button" onClick={() => setShowExpressionCheckIn((value) => !value)}>
              {showExpressionCheckIn ? "Hide AI expression check-in" : "✨ Analyse facial expression (optional)"}
            </button>
            <span>Uses your camera only after you give permission.</span>
          </div>
          {showExpressionCheckIn && <FacialExpressionCheckIn onClose={() => setShowExpressionCheckIn(false)} />}
          {loading ? <p className="muted">Loading your journal...</p> : (
            <form onSubmit={saveEntry}>
              <div className="journal-mood-options" role="group" aria-label="Choose your mood">
                {MOOD_OPTIONS.map((option) => (
                  <button
                    type="button"
                    key={option.value}
                    className={`journal-mood-option${mood === option.value ? " selected" : ""}`}
                    aria-pressed={mood === option.value}
                    onClick={() => setMood(option.value)}
                  >
                    <span className="journal-mood-emoji" aria-hidden="true">{option.emoji}</span>
                    <span>{option.label}</span>
                  </button>
                ))}
              </div>
              <label className="journal-note-label" htmlFor="journal-note">Anything you want to write about? <span>Optional · 1000 characters max</span></label>
              <textarea id="journal-note" value={note} maxLength={1000} onChange={(event) => setNote(event.target.value)} placeholder="Write a little about your day, what happened, or what’s on your mind..." rows={5} />
              <div className="journal-form-footer"><span>{note.length}/1000</span><button className="primary-button" disabled={saving}>{saving ? "Saving..." : todayEntry ? "Update today's entry" : "Save today's entry"}</button></div>
            </form>
          )}
          {error && <div className="error-message" role="alert">{error}</div>}
          {message && <p className="journal-success" role="status">{message}</p>}
        </section>
        <MoodInsights entries={entries} />
        <section className="journal-history">
          <div className="section-heading"><span className="section-kicker">YOUR PAST CHECK-INS</span><h2>Journal history</h2><p className="muted">Only you can access entries saved to your account.</p></div>
          {loading ? <p className="muted">Loading entries...</p> : entries.length === 0 ? (
            <div className="journal-empty"><span aria-hidden="true">✧</span><h3>Your journal starts here</h3><p>Save your first mood check-in above. Your past entries will appear here.</p></div>
          ) : (
            <div className="journal-entry-list">
              {entries.map((entry) => {
                const option = MOOD_OPTIONS.find((item) => item.value === entry.mood);
                return <article className="journal-entry-card" key={entry.id}>
                  <div className="journal-entry-mood"><span>{option?.emoji || "•"}</span><div><strong>{entry.mood}</strong><time>{new Date(`${entry.entry_date}T00:00:00`).toLocaleDateString(undefined, { weekday: "long", day: "numeric", month: "long", year: "numeric" })}</time></div></div>
                  {entry.note ? <p>{entry.note}</p> : <p className="muted journal-no-note">No note added.</p>}
                  {todayEntry?.id === entry.id && <span className="journal-today-tag">Today</span>}
                </article>;
              })}
            </div>
          )}
        </section>
        <p className="journal-disclaimer">Your journal is a personal reflection tool, not a diagnosis or a crisis-support service. If you need urgent help, use Get Help.</p>
      </main>
      <footer className="site-footer">NeuroTune · Student well-being prototype</footer>
    </div>
  );
}

export default function App() {
  const [showAuth, setShowAuth] = useState(false);
  const [showHelp, setShowHelp] = useState(false);
  const [showJournal, setShowJournal] = useState(false);
  const [showProgress, setShowProgress] = useState(false);
  const [showQuickReset, setShowQuickReset] = useState(false);
  const [progressFromJournal, setProgressFromJournal] = useState(false);
  const [authMode, setAuthMode] = useState("login");
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY));
  const [student, setStudent] = useState(null);
  const [result, setResult] = useState(null);
  const [checking, setChecking] = useState(Boolean(token));
  const [sessionError, setSessionError] = useState("");

  useEffect(() => {
    if (!token) {
      setChecking(false);
      return;
    }

    let active = true;
    setChecking(true);

    async function restoreStudentSession() {
      try {
        const profile = await apiRequest("/api/auth/me", {}, token);
        if (!active) return;

        setStudent(profile);

        // Restore this student's latest saved result, if one exists.
        const savedResult = await apiRequest(
          "/api/assessments/completed/latest",
          {},
          token
        );

        if (active) setResult(savedResult || null);
      } catch (err) {
        if (!active) return;

        // A missing assessment is normal for a student taking the test
        // for the first time. Other errors should remain visible.
        if (err.message === "Assessment not found.") {
          setResult(null);
        } else if (
          err.message === "Invalid or expired authentication token."
        ) {
          localStorage.removeItem(TOKEN_KEY);
          setToken(null);
          setStudent(null);
          setResult(null);
          setSessionError("Your session expired. Please sign in again.");
        } else {
          setSessionError(err.message);
        }
      } finally {
        if (active) setChecking(false);
      }
    }

    restoreStudentSession();

    return () => {
      active = false;
    };
  }, [token]);

  function logout() {
    localStorage.removeItem(TOKEN_KEY);
    setToken(null);
    setStudent(null);
    setResult(null);
    setShowJournal(false);
    setShowProgress(false);
    setShowQuickReset(false);
  }

  function authenticated(profile, accessToken) {
    setChecking(true);
    setStudent(profile);
    setResult(null);
    setToken(accessToken);
    setSessionError("");
  }

  if (checking) {
    return <div className="loading-screen">Checking your session...</div>;
  }

  if (showHelp) {
    return <GetHelpPage onBack={() => setShowHelp(false)} />;
  }

  if (showQuickReset && token && student) {
    return <QuickResetPage token={token} onBack={() => setShowQuickReset(false)} onLogout={logout} />;
  }

  if (showProgress && token && student) {
    return <FeedbackDashboard
      token={token}
      onBack={() => {
        setShowProgress(false);
        if (progressFromJournal) setShowJournal(true);
        setProgressFromJournal(false);
      }}
      onLogout={logout}
    />;
  }

  if (showJournal && token && student) {
    return <JournalPage token={token} onBack={() => setShowJournal(false)} onLogout={logout} onShowProgress={() => { setProgressFromJournal(true); setShowJournal(false); setShowProgress(true); }} onShowQuickReset={() => { setShowJournal(false); setShowQuickReset(true); }} />;
  }

  if (!token || !student) {
  if (!showAuth && !sessionError) {
    return (
      <LandingPage
        onShowHelp={() => setShowHelp(true)}
        onStart={(mode) => {
          setAuthMode(mode);
          setShowAuth(true);
        }}
      />
    );
  }

  return (
    <>
      {sessionError && (
        <div className="session-message">{sessionError}</div>
      )}

      <AuthScreen
        initialMode={authMode}
        onAuthenticated={authenticated}
        onShowHelp={() => setShowHelp(true)}
        onBack={() => {
          setShowAuth(false);
          setSessionError("");
        }}
      />
    </>
  );
}

  if (result) {
    return <Results result={result} onRestart={() => setResult(null)} onLogout={logout} token={token} onShowHelp={() => setShowHelp(true)} onShowJournal={() => setShowJournal(true)} onShowProgress={() => { setProgressFromJournal(false); setShowProgress(true); }} onShowQuickReset={() => setShowQuickReset(true)} />;
  }

  return (
    <Assessment
      token={token}
      onResult={setResult}
      onLogout={logout}
      onShowHelp={() => setShowHelp(true)}
      onShowJournal={() => setShowJournal(true)}
      onShowProgress={() => setShowProgress(true)}
      onShowQuickReset={() => setShowQuickReset(true)}
      student={student}
    />
  );
}
