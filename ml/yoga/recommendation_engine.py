"""Explainable content-based yoga recommendations; not a trained effectiveness model."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).with_name("yoga_catalog.json")
DURATION_MAP = {"5": 5, "10": 10, "15": 15, "20": 20, "30+ minutes": 30}

def _responses(assessment_data: dict[str, Any]) -> dict[str, Any]:
    return assessment_data.get("responses", {}) if isinstance(assessment_data, dict) else {}

def extract_features(assessment_data: dict[str, Any], emotional_profile: dict[str, Any]) -> dict[str, Any]:
    r = _responses(assessment_data)
    prefs = emotional_profile.get("preferences", {})
    context = emotional_profile.get("context", {})
    duration_raw = prefs.get("preferred_duration_minutes")
    duration = DURATION_MAP.get(str(duration_raw), 10)
    yoga_selected = "Yoga" in (prefs.get("relaxation_activities") or [])
    no_preference = "No preference" in (prefs.get("relaxation_activities") or [])
    focus = set()
    if r.get("ANX_04") in {"More than half the days", "Nearly every day"}: focus.update({"relaxation", "rest"})
    if r.get("ANX_05") in {"More than half the days", "Nearly every day"} or r.get("DEP_08") in {"More than half the days", "Nearly every day"}: focus.update({"mindful_movement", "gentle_movement"})
    if r.get("DEP_03") in {"More than half the days", "Nearly every day"}: focus.update({"wind_down", "rest"})
    if r.get("DEP_04") in {"More than half the days", "Nearly every day"}: focus.update({"gentle_movement", "study_break"})
    if r.get("DEP_07") in {"More than half the days", "Nearly every day"}: focus.update({"focus", "mindfulness"})
    if not focus: focus.update({"relaxation", "gentle_movement"})
    mood = context.get("current_mood")
    if mood in {"Anxious", "Overwhelmed", "Frustrated"}: focus.update({"relaxation", "wind_down"})
    if mood == "Exhausted": focus.update({"rest", "gentle_movement"})
    return {"focus_tags": sorted(focus), "preferred_duration_minutes": duration, "yoga_selected": yoga_selected, "no_preference": no_preference, "mood": mood, "stress_sources": context.get("stress_sources", []), "academic_functioning": context.get("academic_functioning")}

def _safety_allows_routine(safety: dict[str, Any], recommendation_result: dict[str, Any]) -> bool:
    if recommendation_result.get("routine_activities_suspended") is True: return False
    if safety.get("urgent_support_required") is True: return False
    if safety.get("requires_safety_follow_up") is True: return False
    if safety.get("support_level") not in {"self_care", "guided_support"}: return False
    return True

def recommend_yoga(assessment_data: dict[str, Any], emotional_profile: dict[str, Any], safety_assessment: dict[str, Any], recommendation_result: dict[str, Any], top_k: int = 6, catalog_path: str | Path | None = None) -> dict[str, Any]:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20: raise ValueError("top_k must be an integer from 1 to 20")
    features = extract_features(assessment_data, emotional_profile)
    if not _safety_allows_routine(safety_assessment, recommendation_result):
        return {"status":"routine_activities_suspended", "recommendations":[], "message":"Yoga and other routine activities are paused under the existing safety assessment. Please follow the human-support guidance shown in your results.", "features_used": {"preferred_duration_minutes":features["preferred_duration_minutes"]}, "engine_version":"1.0.0-content-based", "limitations":["No yoga activity is recommended when the existing safety workflow suspends routine activities or requires safety follow-up."]}
    if not (features["yoga_selected"] or features["no_preference"]):
        return {"status":"preference_not_selected", "recommendations":[], "message":"Yoga was not selected in your activity preferences. You can still explore yoga if you choose, but this result does not assume you want it.", "features_used":{"preferred_duration_minutes":features["preferred_duration_minutes"]}, "engine_version":"1.0.0-content-based", "limitations":["Recommendations respect the activity preference recorded in the assessment."]}
    path = Path(catalog_path) if catalog_path else CATALOG_PATH
    catalog = json.loads(path.read_text(encoding="utf-8"))
    ranked=[]
    for item in catalog["activities"]:
        tags=set(item.get("focus_tags", [])); wanted=set(features["focus_tags"])
        overlap=len(tags & wanted) / max(1, len(wanted))
        duration_score=max(0.0, 1.0-abs(int(item["duration_minutes"])-features["preferred_duration_minutes"])/30.0)
        kind_bonus=0.08 if item["kind"]=="session" else 0.0
        score=round(0.72*overlap+0.20*duration_score+kind_bonus,4)
        matched=sorted(tags & wanted)
        reason="Matched your stated activity preference"
        if matched: reason += " and assessment themes: " + ", ".join(matched)
        reason += f"; duration is close to your {features['preferred_duration_minutes']}-minute preference."
        ranked.append((score,item,reason))
    ranked.sort(key=lambda x:(-x[0], abs(int(x[1]["duration_minutes"])-features["preferred_duration_minutes"]), x[1]["activity_id"]))
    # Ensure a mix of individual practices and complete routines in the returned set.
    chosen=[]
    for kind in ("session","pose","breathing"):
        match=next((x for x in ranked if x[1]["kind"]==kind),None)
        if match and match not in chosen: chosen.append(match)
    for entry in ranked:
        if entry not in chosen and len(chosen)<top_k: chosen.append(entry)
    chosen=chosen[:top_k]
    return {"status":"ok", "engine_version":"1.0.0-content-based", "recommendation_method":"Explainable content-based ranking; not a trained model of effectiveness.", "features_used":{"focus_tags":features["focus_tags"],"preferred_duration_minutes":features["preferred_duration_minutes"]}, "recommendations":[{"activity_id":item["activity_id"],"kind":item["kind"],"name":item["name"],"category":item["category"],"description":item["description"],"duration_minutes":item["duration_minutes"],"difficulty":item["difficulty"],"intensity":item["intensity"],"steps":item["steps"],"modifications":item["modifications"],"precautions":item["precautions"],"reason":reason,"relevance_score":score,"source_review_required":item["source_review_required"]} for score,item,reason in chosen], "limitations":["Relevance scores are rule-based matching scores, not probabilities or evidence of clinical effectiveness.","Activities are optional wellness education, not treatment or diagnosis.","The catalogue and all pose instructions and precautions require qualified yoga-instructor review before real-world use.","The questionnaire does not collect individual physical restrictions; students must choose only movements comfortable for them."]}
