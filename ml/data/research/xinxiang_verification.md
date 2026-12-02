# Xinxiang Dataset Verification & NeuroTune Compatibility Report

**Verification Date:** 2026-12-02

## 1. Source Verification

- **Requested Repository:** `https://zenodo.org/records/10404984` (DOI: `10.5281/zenodo.10404984`)
- **Latest Public Version:** Zenodo record `10423537` (DOI: `10.5281/zenodo.10423537`, ConceptDOI: `10.5281/zenodo.10404983`). The four scale CSVs (`gad7.csv`, `phq9.csv`, `pss.csv`, `isi.csv`) have identical MD5 checksums across `10404984` and `10423537`.
- **Original Publication:** Su, Z., Liu, R., Wei, Y., Zhang, R., Xu, X., Zhu, Y., Wang, Y., Liang, L., Wang, L., Zhang, F., & Zhang, X. (2024). *Temporal dynamics in psychological assessments: a novel dataset with scales and response times*. *Scientific Data*, 11, 1046. DOI: `10.1038/s41597-024-03888-8`.
- **License & Permitted Usage:** `CC-BY-4.0` (`open` access). Permits sharing and adaptation for research/ML development with proper attribution.
- **Population & Sample Size:** `24,292` university students at Xinxiang Medical University, collected between February 27 and March 17, 2021 via a mobile application.
- **Privacy & Identifiers:** Public scale CSVs contain an anonymized integer `export_id` (`61737`–`101310`) and no directly identifying participant data. `demographic.csv` in `10423537` was intentionally not downloaded.
- **Cross-Instrument Linkage:** All 4 scale CSVs share the exact same `24,292` unique `export_id` values (`0` duplicates, `0` unmatched IDs). Cross-instrument linkage via `export_id` is empirically and scientifically justified.

## 2. Questionnaire Versions & Encoding

| File | Instrument | Items | Raw Item Encoding | Precomputed `score` Range | Response Time Columns |
|---|---|---:|---|---|---|
| `gad7.csv` | GAD-7 | 7 (`question1`–`question7`) | `0–3` | `0–21` | `time1`–`time7` (seconds) |
| `phq9.csv` | PHQ-9 | 9 (`question1`–`question9`) | `0–3` | `0–27` | `time1`–`time9` (seconds) |
| `pss.csv` | **PSS-14** | 14 (`question1`–`question14`) | **`1–5`** | `0–56` | `time1`–`time14` (seconds) |
| `isi.csv` | **ISI** | 7 (`question1`–`question7`) | `0–4` | `0–28` | `time1`–`time7` (seconds) |

## 3. NeuroTune Compatibility (`v1`)

- **Directly Compatible:**
  - `gad7.csv` matches NeuroTune `GAD-7` (`ANX_01`–`ANX_07`, `0–3`, total `0–21`).
  - `phq9.csv` matches NeuroTune `PHQ-9` (`DEP_01`–`DEP_09`, `0–3`, total `0–27`, item 9 safety item).
- **Incompatible / Missing Features:**
  - **Stress (`PSS-14` vs. `PSS-10`):** `pss.csv` uses the 14-item PSS (`1–5` raw encoding), whereas NeuroTune reserves `PSS-10` (`0–4`, currently `disabled_placeholder`).
  - **Sleep (`ISI` vs. `PROMIS Sleep Disturbance 4a`):** `isi.csv` uses the 7-item Insomnia Severity Index (`0–4`), whereas NeuroTune reserves `PROMIS Sleep Disturbance 4a` (`disabled_placeholder`).
  - **Missing in Dataset:** Fatigue (`PROMIS Fatigue 4a`), Student Context (`CTX_01`–`CTX_04`), Intervention Preferences (`PREF_01`–`PREF_03`), and `ASQ candidate` (`SAF_01`–`SAF_05`) do not exist in the Xinxiang dataset.
  - **Extra in Dataset:** Item-level response times (`time1`–`timeK` in seconds) are present in Xinxiang but not yet captured in NeuroTune `v1`.

## 4. ML Feasibility Assessment

1. **Cross-domain symptom prediction:** **Feasible** (e.g., predicting elevated PHQ-9 or GAD-7 from other domains + response-time dynamics, strictly excluding same-instrument `score` and same-instrument items to prevent leakage).
2. **Unsupervised emotional profile clustering:** **Feasible & High Value** — `24,292` linked multi-domain profiles (`GAD-7`, `PHQ-9`, `PSS-14`, `ISI` + response times) enable discovering empirical student distress phenotypes without diagnostic labels.
3. **Questionnaire response-pattern & response-time analysis:** **Feasible** — item-level response times allow studying careless/speeded responding, hesitation (e.g., on `PHQ-9` item 9), and data-quality filtering.
4. **Adaptive questionnaire development:** **Feasible** — large `N=24,292` item-level matrix supports Item Response Theory (IRT) / short-form informativeness analysis.
5. **Longitudinal prediction:** **Not Feasible** — `duplicate_ids = 0` across all files; the dataset is strictly cross-sectional (single wave, Feb–Mar 2021).
