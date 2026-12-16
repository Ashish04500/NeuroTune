import LandingPage from "./LandingPage";
import { useEffect, useMemo, useState } from "react";
import questionnaire from "./data/questionnaire.json";
import "./App.css";
import "./Journal.css";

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
    college_name: "",
    department: "",
    course: "",
    academic_year: "",
  });

  function update(event) {
    setForm({ ...form, [event.target.name]: event.target.value });
  }

  async function submit(event) {
    event.preventDefault();
    setError("");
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

function GetHelpPage({ onBack }) {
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
          If you need support, these national services are a starting point. You can use this page without signing in.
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

        <section className="help-guidance-card">
          <h2>Looking for in-person professional care?</h2>
          <p>You can visit the psychiatry or mental-health outpatient department at a government medical college or hospital. If the situation is urgent, go directly to the nearest hospital emergency department. For immediate danger, call 112.</p>
          <p className="help-small-note">NeuroTune does not verify individual doctors, clinics, hospital availability, or appointment slots. Please confirm details directly with the healthcare facility.</p>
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

function Assessment({ token, onResult, onLogout, onShowHelp, onShowJournal }) {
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
            <div className="yoga-card-art" aria-hidden="true">
              <span>{item.kind === "pose" ? "◌" : item.kind === "session" ? "✧" : "〰"}</span>
              <small>{item.kind === "pose" ? "MOVE GENTLY" : item.kind === "session" ? "TAKE A MOMENT" : "BREATHE EASY"}</small>
            </div>
            <div className="yoga-card-content">
              <div className="yoga-card-meta">
                <span className="yoga-kind">{item.kind === "pose" ? "Individual pose" : item.kind === "session" ? "Complete session" : "Breathing practice"}</span>
                <span className="yoga-time">{item.duration_minutes} min <span aria-hidden="true">·</span> {item.difficulty}</span>
              </div>
              <h3>{item.name}</h3>
              <p className="yoga-description">{item.description}</p>
              <div className="yoga-match"><span aria-hidden="true">✦</span><p>{item.reason}</p></div>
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

function Results({ result, onRestart, onLogout, token, onShowHelp, onShowJournal }) {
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

function JournalPage({ token, onBack, onLogout }) {
  const [mood, setMood] = useState("");
  const [note, setNote] = useState("");
  const [entries, setEntries] = useState([]);
  const [todayEntry, setTodayEntry] = useState(null);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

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

  if (showJournal && token && student) {
    return <JournalPage token={token} onBack={() => setShowJournal(false)} onLogout={logout} />;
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
    return <Results result={result} onRestart={() => setResult(null)} onLogout={logout} token={token} onShowHelp={() => setShowHelp(true)} onShowJournal={() => setShowJournal(true)} />;
  }

  return (
    <Assessment
      token={token}
      onResult={setResult}
      onLogout={logout}
      onShowHelp={() => setShowHelp(true)}
      onShowJournal={() => setShowJournal(true)}
      student={student}
    />
  );
}
