"""Feature extraction for NeuroTune Yoga Dataset v1. Mirrors current ml/yoga/recommendation_engine.py."""
from typing import Any
DURATION_MAP = {"5":5,"10":10,"15":15,"20":20,"30+ minutes":30}
def extract_features(assessment_data: dict[str, Any], emotional_profile: dict[str, Any]) -> dict[str, Any]:
    r = assessment_data.get("responses", {}) if isinstance(assessment_data, dict) else {}
    prefs = emotional_profile.get("preferences", {})
    context = emotional_profile.get("context", {})
    raw = prefs.get("preferred_duration_minutes")
    duration = DURATION_MAP.get(str(raw), 10)
    activities = prefs.get("relaxation_activities") or []
    yoga_selected = "Yoga" in activities
    no_preference = "No preference" in activities
    focus=set()
    if r.get("ANX_04") in {"More than half the days","Nearly every day"}: focus.update({"relaxation","rest"})
    if r.get("ANX_05") in {"More than half the days","Nearly every day"} or r.get("DEP_08") in {"More than half the days","Nearly every day"}: focus.update({"mindful_movement","gentle_movement"})
    if r.get("DEP_03") in {"More than half the days","Nearly every day"}: focus.update({"wind_down","rest"})
    if r.get("DEP_04") in {"More than half the days","Nearly every day"}: focus.update({"gentle_movement","study_break"})
    if r.get("DEP_07") in {"More than half the days","Nearly every day"}: focus.update({"focus","mindfulness"})
    if not focus: focus.update({"relaxation","gentle_movement"})
    mood=context.get("current_mood")
    if mood in {"Anxious","Overwhelmed","Frustrated"}: focus.update({"relaxation","wind_down"})
    if mood == "Exhausted": focus.update({"rest","gentle_movement"})
    return {"focus_tags":sorted(focus),"preferred_duration_minutes":duration,"yoga_selected":yoga_selected,"no_preference":no_preference,"mood":mood,"stress_sources":context.get("stress_sources",[]),"academic_functioning":context.get("academic_functioning")}
