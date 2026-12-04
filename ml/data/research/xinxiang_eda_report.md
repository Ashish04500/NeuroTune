# Xinxiang Dataset Exploratory Data Analysis (EDA) Report

Generated from `ml/data/research/xinxiang_eda.py` against raw files in `ml/data/raw/xinxiang/` (without modifying raw files or removing duplicate response patterns).

## 1. File Dimensions, Missingness & Identifiers

| File | Rows | Columns | Missing Values | Exact Duplicate Rows | ID Column | Unique IDs | Duplicate IDs |
|---|---:|---:|---:|---:|---|---:|---:|
| `gad7.csv` | 24,292 | 16 | 0 | 0 | `export_id` | 24,292 | 0 |
| `phq9.csv` | 24,292 | 20 | 0 | 0 | `export_id` | 24,292 | 0 |
| `pss.csv` | 24,292 | 30 | 0 | 0 | `export_id` | 24,292 | 0 |
| `isi.csv` | 24,292 | 16 | 0 | 0 | `export_id` | 24,292 | 0 |

- **Data Types:** `export_id`, `score`, and `question*` columns are `int64`; `time*` columns are `float64`.
- **Cross-File Linkage:** `export_id` sets and row order match 100% (`24,292 / 24,292` intersection, `0` unmatched) across all four files.

## 2. Item Ranges & Validity

- **`gad7.csv`**: `question1`–`question7` all fall strictly in `[0, 3]` (4 unique values); `score` in `[0, 21]`. No out-of-range values.
- **`phq9.csv`**: `question1`–`question9` all fall strictly in `[0, 3]` (4 unique values); `score` in `[0, 27]`. No out-of-range values.
- **`pss.csv`**: `question1`–`question14` all fall strictly in `[1, 5]` (5 unique values); `score` in `[0, 56]` (shifted to `0–4` and reverse-scored for `score`). No out-of-range values.
- **`isi.csv`**: `question1`–`question7` all fall strictly in `[0, 4]` (5 unique values); `score` in `[0, 28]`. No out-of-range values.

## 3. Response-Time Features (`time1`–`timeK`)

- **Units:** Seconds (`float64`).
- **Distributions:**
  - `gad7.csv`: medians `1.19s` (`time6`) to `4.42s` (`time1`); max up to `5,266.93s` (`time2`); `0` negative or zero values.
  - `phq9.csv`: medians `1.85s` (`time5`) to `5.61s` (`time1`); max up to `5,370.34s` (`time1`); `0` negative or zero values.
  - `pss.csv`: medians `1.59s` (`time3`) to `5.13s` (`time14`); max up to `13,768.50s` (`time11`); `0` negative or zero values.
  - `isi.csv`: medians `1.55s` (`time2`) to `4.67s` (`time7`); max up to `6,321.19s` (`time1`); `0` negative values, `1` zero value each in `time2` and `time3`.
- **Quality Note:** Extreme right-tail response times (hours) indicate mobile-app backgrounding/session pauses and require winsorization/log-scaling or outlier filtering in downstream ML pipelines.

## 4. Target Variables & Data Leakage Risks

- **Precomputed `score` Leakage:** Every CSV includes `score`, which is an exact deterministic function of that file's `question*` columns. Models must **never** include `score` or same-instrument items as features when predicting that instrument's score/band.
- **Recommended Research Objective:**
  1. **Primary:** Unsupervised multi-domain emotional profile clustering (`GAD-7`, `PHQ-9`, `PSS-14`, `ISI` + response-time quality features) to identify distinct student distress phenotypes.
  2. **Secondary:** Cross-domain symptom prediction (e.g., predicting `PHQ-9` / `GAD-7` severity or `DEP_09` risk indicator from *other* domains and response-time dynamics) and careless-responding detection.
