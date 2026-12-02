# NeuroTune Questionnaire References & Permission Status

> **Prototype Restriction:** This module is restricted to synthetic demonstration cases pending clinical and ethical review. It must not be used for clinical diagnosis or automated crisis intervention.

---

## Verified Information (Active for Synthetic Demonstration Only)

Verification Date: **2026-12-02**

### 1. GAD-7 (Generalized Anxiety Disorder-7)
- **Question IDs:** `ANX_01`–`ANX_07`
- **Implementation Status:** `active` (synthetic demonstration only)
- **Original Publication:** Spitzer RL, Kroenke K, Williams JBW, Löwe B. A brief measure for assessing generalized anxiety disorder: the GAD-7. *Archives of Internal Medicine*. 2006;166(10):1092–1097. PubMed: https://pubmed.ncbi.nlm.nih.gov/16717171/
- **Official Instrument Repository URL:** https://www.phqscreeners.com/ (Pfizer PHQ Screeners)
- **Permission Status:** `pfizer_free_reproduction_no_permission_required`
- **Permission Evidence:** Developed by Drs. Robert L. Spitzer, Janet B.W. Williams, Kurt Kroenke, and colleagues with an educational grant from Pfizer Inc. Official Pfizer PHQ Screeners / APA distributions state: *"No permission required to reproduce, translate, display or distribute."* (Not classified as public domain; copyright remains with Pfizer Inc. under free-reproduction terms.)
- **Verified Scoring:** `0` = Not at all, `1` = Several days, `2` = More than half the days, `3` = Nearly every day; total range `0–21`; severity bands `0–4` (Minimal), `5–9` (Mild), `10–14` (Moderate), `15–21` (Severe).

### 2. PHQ-9 (Patient Health Questionnaire-9)
- **Question IDs:** `DEP_01`–`DEP_09`
- **Implementation Status:** `active` (synthetic demonstration only)
- **Original Publication:** Kroenke K, Spitzer RL, Williams JB. The PHQ-9: validity of a brief depression severity measure. *Journal of General Internal Medicine*. 2001;16(9):606–613. PubMed: https://pubmed.ncbi.nlm.nih.gov/11556941/
- **Official Instrument Repository URL:** https://www.phqscreeners.com/ (Pfizer PHQ Screeners)
- **Permission Status:** `pfizer_free_reproduction_no_permission_required`
- **Permission Evidence:** Developed by Drs. Robert L. Spitzer, Janet B.W. Williams, Kurt Kroenke, and colleagues with an educational grant from Pfizer Inc. Official Pfizer PHQ Screeners / APA distributions state: *"No permission required to reproduce, translate, display or distribute."* (Not classified as public domain; copyright remains with Pfizer Inc. under free-reproduction terms.)
- **Verified Scoring:** `0` = Not at all, `1` = Several days, `2` = More than half the days, `3` = Nearly every day; total range `0–27`; severity bands `0–4` (Minimal), `5–9` (Mild), `10–14` (Moderate), `15–19` (Moderately severe), `20–27` (Severe).
- **Safety Screening Limitation:** Item 9 (`DEP_09`) is flagged (`safety_flag: true`) for independent safety follow-up evaluation. A positive response (`>= 1`) triggers `requires_safety_follow_up: true`; a missing response remains `undetermined`. **A negative PHQ-9 item 9 response (`0`) is NOT proof of overall safety** (`overall_safety_determined: false`).

### 3. Custom NeuroTune Items (`CTX_01`–`CTX_04`, `PREF_01`–`PREF_03`)
- **Implementation Status:** `active`
- **Permission Status:** `custom_internal`
- **Verification Date:** 2026-12-02 (authored internally per NeuroTune Phase 1 specification)
- **Scoring:** Excluded from clinical severity scores (`score_mapping: null`, `contributes_to_clinical_severity: false`).

---

## Unverified Information (Disabled Placeholders)

The following instruments have **not** been verified for verbatim wording, electronic administration permissions, licensing, or institutional clinical/ethical governance as of **2026-12-02**. They are retained strictly as `disabled_placeholder` items without fabricated wording or scoring tables.

### 4. PSS-10 (Perceived Stress Scale - 10)
- **Question IDs:** `STR_01`–`STR_10`
- **Implementation Status:** `disabled_placeholder`
- **Original Publication:** Cohen S, Kamarck T, Mermelstein R. A global measure of perceived stress. *Journal of Health and Social Behavior*. 1983;24(4):385–396; Cohen S, Williamson G. Perceived stress in a probability sample of the United States (1988).
- **Permission Status:** `unverified_pending_permission` — Electronic administration and reproduction permissions remain unverified.
- **Configured Rules (Synthetic Testing Only):** `0–4` per item; reverse-scored items `STR_04`, `STR_05`, `STR_07`, `STR_08` (`4 - raw_score`); total `0–40`; no clinical severity thresholds.

### 5. PROMIS Fatigue 4a
- **Question IDs:** `FAT_01`–`FAT_04`
- **Implementation Status:** `disabled_placeholder`
- **Source:** HealthMeasures / PROMIS Short Form v1.0 – Fatigue 4a
- **Permission Status:** `unverified_requires_license` — Verbatim wording, item-level scoring, and official T-score conversion tables are unverified and reserved without fabrication.

### 6. PROMIS Sleep Disturbance 4a
- **Question IDs:** `SLP_01`–`SLP_04`
- **Implementation Status:** `disabled_placeholder`
- **Source:** HealthMeasures / PROMIS Short Form v1.0 – Sleep Disturbance 4a
- **Permission Status:** `unverified_requires_license` — Verbatim wording, item-level scoring, and official T-score conversion tables are unverified and reserved without fabrication.

### 7. ASQ Candidate (Ask Suicide-Screening Questions)
- **Question IDs:** `SAF_01`–`SAF_05`
- **Implementation Status:** `disabled_placeholder`
- **Source:** National Institute of Mental Health (NIMH) Ask Suicide-Screening Questions (ASQ) Toolkit
- **Permission Status:** `unverified_pending_permission` — Verbatim wording and clinical/ethical safety protocol remain unverified. Automated emergency contact notifications are disabled.
