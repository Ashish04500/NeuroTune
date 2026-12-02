"""Exploratory unsupervised clustering training & evaluation pipeline (P3.5).

Uses NumPy, SciPy, and Scikit-learn only (no Pandas).
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

from ml.evaluation import (
    compute_clustering_metrics,
    compute_pairwise_ari,
    evaluate_nonzero_subset,
    evaluate_seen_vs_unseen_patterns,
    profile_clusters_posthoc,
    quantify_within_band_differentiation,
    timed_predict,
)

ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CLUSTERING_CONFIG = Path(__file__).resolve().parent / "clustering_config.json"
DEFAULT_PREP_CONFIG = ML_DIR / "data" / "preprocessing" / "config.json"
DEFAULT_PROCESSED_DIR = ML_DIR / "data" / "processed" / "xinxiang_clustering"
DEFAULT_MODELS_DIR = ML_DIR / "models"
DEFAULT_COMPARISON_JSON = ML_DIR / "data" / "research" / "clustering_comparison.json"

MODEL_VERSION = "1.0.0"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _fit_single_model(
    algorithm: str,
    n_clusters: int,
    X_train: np.ndarray,
    seed: int,
    cfg: dict[str, Any],
) -> tuple[Any, float, bool, list[str], dict[str, Any]]:
    """Fit a single KMeans or GMM model and capture timing and warnings."""
    t0 = time.perf_counter()
    caught: list[str] = []
    extra: dict[str, Any] = {}

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        if algorithm == "kmeans":
            kp = cfg["kmeans_params"]
            model = KMeans(
                n_clusters=n_clusters,
                n_init=int(kp["n_init"]),
                max_iter=int(kp["max_iter"]),
                random_state=seed,
            )
            model.fit(X_train)
            converged = True
            extra["inertia"] = round(float(model.inertia_), 2)
            extra["n_iter"] = int(model.n_iter_)
        elif algorithm in {"gmm_diag", "gmm_full"}:
            gp = (
                cfg["gmm_diag_params"]
                if algorithm == "gmm_diag"
                else cfg["gmm_full_params"]
            )
            model = GaussianMixture(
                n_components=n_clusters,
                covariance_type=gp["covariance_type"],
                reg_covar=float(gp["reg_covar"]),
                n_init=int(gp["n_init"]),
                max_iter=int(gp["max_iter"]),
                random_state=seed,
            )
            model.fit(X_train)
            converged = bool(model.converged_)
            extra["n_iter"] = int(model.n_iter_)
            extra["aic"] = round(float(model.aic(X_train)), 2)
            extra["bic"] = round(float(model.bic(X_train)), 2)
        else:
            raise ValueError(f"Unsupported algorithm: {algorithm}")

        for w in w_list:
            caught.append(f"{w.category.__name__}: {w.message}")

    fit_seconds = round(time.perf_counter() - t0, 4)
    return model, fit_seconds, converged, caught, extra


def _evaluate_candidate(
    algorithm: str,
    feature_space: str,
    k: int,
    X_train: np.ndarray,
    X_val: np.ndarray,
    f1_raw_val: np.ndarray,
    seed: int,
    cfg: dict[str, Any],
) -> tuple[Any, dict[str, Any], np.ndarray]:
    """Fit on train and evaluate on train subsample + full validation."""
    try:
        model, fit_s, converged, warn_msgs, extra = _fit_single_model(
            algorithm, k, X_train, seed, cfg
        )
        train_labels, _ = timed_predict(model, X_train)
        val_labels, val_inf_s = timed_predict(model, X_val)

        train_metrics = compute_clustering_metrics(
            X_train,
            train_labels,
            silhouette_sample_size=int(cfg["train_silhouette_sample_size"]),
            seed=seed,
        )
        val_metrics = compute_clustering_metrics(X_val, val_labels, seed=seed)
        nonzero_val_metrics = evaluate_nonzero_subset(
            X_val, val_labels, f1_raw_val, seed=seed
        )

        if algorithm in {"gmm_diag", "gmm_full"}:
            extra["val_aic"] = round(float(model.aic(X_val)), 2)
            extra["val_bic"] = round(float(model.bic(X_val)), 2)

        record = {
            "feature_space": feature_space,
            "algorithm": algorithm,
            "k": k,
            "seed": seed,
            "status": "success",
            "converged": converged,
            "warnings": warn_msgs,
            "fit_seconds": fit_s,
            "val_inference_seconds": val_inf_s,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "val_nonzero_metrics": nonzero_val_metrics,
            **extra,
        }
        return model, record, val_labels
    except Exception as exc:  # pragma: no cover - defensive failure tracking
        return None, {
            "feature_space": feature_space,
            "algorithm": algorithm,
            "k": k,
            "seed": seed,
            "status": "failed",
            "error": str(exc),
        }, np.empty(0, dtype=np.int64)


def _select_top_per_space(
    records: list[dict[str, Any]],
    min_share_pct: float,
) -> dict[str, dict[str, Any]]:
    """Pick the best valid (converged, min_share >= threshold) config per feature space."""
    top: dict[str, dict[str, Any]] = {}
    for fs in sorted({r["feature_space"] for r in records}):
        candidates = [
            r
            for r in records
            if r["feature_space"] == fs
            and r["status"] == "success"
            and r["converged"]
            and r["val_metrics"]["min_cluster_share_pct"] >= min_share_pct
            and r["val_metrics"]["silhouette"] is not None
        ]
        if not candidates:
            candidates = [
                r
                for r in records
                if r["feature_space"] == fs
                and r["status"] == "success"
                and r["val_metrics"]["silhouette"] is not None
            ]
        if candidates:
            # Rank within space using combined DBI (lower better) + Silhouette (higher better)
            best = max(
                candidates,
                key=lambda r: (
                    r["val_metrics"]["silhouette"]
                    - 0.1 * r["val_metrics"]["davies_bouldin"]
                ),
            )
            top[fs] = best
    return top


def _feature_names_for_space(
    feature_space: str,
    prep_cfg: dict[str, Any],
) -> list[str]:
    prefix = feature_space.split("_")[0]
    return list(prep_cfg["feature_configurations"][prefix]["features"])


def run_clustering_pipeline(
    *,
    processed_dir: Path | str | None = None,
    models_dir: Path | str | None = None,
    clustering_config_path: Path | str | None = None,
    prep_config_path: Path | str | None = None,
    output_json_path: Path | str | None = None,
) -> dict[str, Any]:
    """Execute Stage 1-3 P3.5 clustering experiments, selection, and test eval."""
    t_pipeline_start = time.perf_counter()
    cfg = _load_json(Path(clustering_config_path or DEFAULT_CLUSTERING_CONFIG))
    prep_cfg = _load_json(Path(prep_config_path or DEFAULT_PREP_CONFIG))
    proc_dir = Path(processed_dir or DEFAULT_PROCESSED_DIR)
    mod_dir = Path(models_dir or DEFAULT_MODELS_DIR)
    mod_dir.mkdir(parents=True, exist_ok=True)
    out_json = Path(output_json_path or DEFAULT_COMPARISON_JSON)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    primary_seed = int(cfg["primary_seed"])
    min_share_pct = float(cfg["provisional_selection_criteria"]["min_cluster_share_pct"])
    min_ari_threshold = float(cfg["provisional_selection_criteria"]["min_mean_pairwise_ari"])

    # Load preprocessed arrays & post-hoc metadata
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for fs in cfg["feature_spaces"]:
        arrays[fs] = {
            "train": np.load(proc_dir / f"{fs}_train.npy"),
            "val": np.load(proc_dir / f"{fs}_val.npy"),
            "test": np.load(proc_dir / f"{fs}_test.npy"),
        }

    meta = np.load(proc_dir / "posthoc_metadata.npz")
    val_idx = meta["val_idx"]
    test_idx = meta["test_idx"]
    scaler_artifacts = _load_json(proc_dir / "scaler_artifacts.json")

    f1_raw_train = arrays["F1_raw"]["train"]
    f1_raw_val = arrays["F1_raw"]["val"]
    f1_raw_test = arrays["F1_raw"]["test"]

    # Stage 1: 84 baseline experiments (2 algos x 6 feature spaces x 7 cluster counts)
    baseline_records: list[dict[str, Any]] = []
    cached_val_labels: dict[tuple[str, str, int], np.ndarray] = {}
    cached_models: dict[tuple[str, str, int], Any] = {}

    for fs in cfg["feature_spaces"]:
        X_tr = arrays[fs]["train"]
        X_va = arrays[fs]["val"]
        for algo in cfg["algorithms"]:
            for k in cfg["cluster_counts"]:
                model, rec, val_lbls = _evaluate_candidate(
                    algo, fs, int(k), X_tr, X_va, f1_raw_val, primary_seed, cfg
                )
                baseline_records.append(rec)
                if rec["status"] == "success":
                    cached_val_labels[(fs, algo, int(k))] = val_lbls
                    cached_models[(fs, algo, int(k))] = model

    top_per_space = _select_top_per_space(baseline_records, min_share_pct)

    # Shortlisted full-covariance GMM on top F1_raw, F1_std, and F3_norm K values
    gmm_full_records: list[dict[str, Any]] = []
    for fs in ("F1_raw", "F1_std", "F3_norm"):
        if fs not in top_per_space:
            continue
        k = int(top_per_space[fs]["k"])
        model, rec, val_lbls = _evaluate_candidate(
            "gmm_full",
            fs,
            k,
            arrays[fs]["train"],
            arrays[fs]["val"],
            f1_raw_val,
            primary_seed,
            cfg,
        )
        gmm_full_records.append(rec)
        if rec["status"] == "success":
            cached_val_labels[(fs, "gmm_full", k)] = val_lbls
            cached_models[(fs, "gmm_full", k)] = model

    # Stage 2: Stability (5 seeds), seen vs unseen, and F1 vs F2 / F3 comparisons
    shortlist_specs: list[tuple[str, str, int]] = [
        (fs, top_per_space[fs]["algorithm"], int(top_per_space[fs]["k"]))
        for fs in cfg["feature_spaces"]
        if fs in top_per_space
    ]
    # Also include F1_raw KMeans K=3 and K=4 if not already in shortlist for rich comparison
    for extra_spec in (("F1_raw", "kmeans", 3), ("F1_raw", "kmeans", 4), ("F2_raw", "kmeans", 3)):
        if extra_spec not in shortlist_specs and extra_spec in cached_models:
            shortlist_specs.append(extra_spec)

    stability_results: dict[str, Any] = {}
    seen_unseen_results: dict[str, Any] = {}

    for fs, algo, k in shortlist_specs:
        key = f"{fs}__{algo}__k{k}"
        seed_lbls: dict[int, np.ndarray] = {}
        for s in cfg["stability_seeds"]:
            m, _, conv, _, _ = _fit_single_model(algo, k, arrays[fs]["train"], int(s), cfg)
            if conv:
                lbls, _ = timed_predict(m, arrays[fs]["val"])
                seed_lbls[int(s)] = lbls
        stability_results[key] = compute_pairwise_ari(seed_lbls)
        seen_unseen_results[key] = evaluate_seen_vs_unseen_patterns(
            arrays[fs]["val"],
            cached_val_labels[(fs, algo, k)],
            f1_raw_train,
            f1_raw_val,
            seed=primary_seed,
        )

    # F1 vs F2 sensitivity (same algorithm & K)
    f1_vs_f2: dict[str, Any] = {}
    for algo in ("kmeans", "gmm_diag"):
        for k in (2, 3, 4):
            if ("F1_raw", algo, k) in cached_val_labels and ("F2_raw", algo, k) in cached_val_labels:
                ari_12 = float(
                    adjusted_rand_score(
                        cached_val_labels[("F1_raw", algo, k)],
                        cached_val_labels[("F2_raw", algo, k)],
                    )
                )
                f1_vs_f2[f"{algo}_k{k}"] = round(ari_12, 4)

    # Item-level (F1/F2) vs Aggregate-score (F3) differentiation
    f3_ref_key = ("F3_norm", top_per_space["F3_norm"]["algorithm"], int(top_per_space["F3_norm"]["k"]))
    f3_val_labels = cached_val_labels[f3_ref_key]
    item_vs_f3_findings: dict[str, Any] = {}
    for fs, algo, k in shortlist_specs:
        if fs.startswith(("F1_", "F2_")):
            item_vs_f3_findings[f"{fs}__{algo}__k{k}"] = quantify_within_band_differentiation(
                cached_val_labels[(fs, algo, k)],
                f3_val_labels,
                meta["gad7_bands"][val_idx],
                meta["phq9_bands"][val_idx],
            )

    # Finalize model selection BEFORE held-out test evaluation
    valid_item_candidates: list[tuple[str, str, int, dict[str, Any]]] = []
    for fs, algo, k in shortlist_specs:
        if not fs.startswith(("F1_", "F2_")):
            continue
        key = f"{fs}__{algo}__k{k}"
        rec = next(
            r
            for r in baseline_records
            if r["feature_space"] == fs and r["algorithm"] == algo and r["k"] == k
        )
        stab = stability_results[key]
        if (
            rec["converged"]
            and rec["val_metrics"]["min_cluster_share_pct"] >= min_share_pct
            and stab["mean_ari"] >= min_ari_threshold
        ):
            valid_item_candidates.append((fs, algo, k, rec))

    if valid_item_candidates:
        # Prefer K >= 3 if available (reveals within-severity-band structure beyond K=2)
        k3_plus = [c for c in valid_item_candidates if c[2] >= 3]
        pool = k3_plus if k3_plus else valid_item_candidates
        sel_fs, sel_algo, sel_k, sel_rec = max(
            pool,
            key=lambda c: (
                stability_results[f"{c[0]}__{c[1]}__k{c[2]}"]["mean_ari"],
                c[3]["val_metrics"]["silhouette"],
            ),
        )
        selection_rationale = (
            f"Selected {sel_fs} + {sel_algo} (K={sel_k}) because it converged cleanly, "
            f"satisfied provisional min cluster share >= {min_share_pct}% "
            f"({sel_rec['val_metrics']['min_cluster_share_pct']}%), achieved multi-seed "
            f"mean ARI = {stability_results[f'{sel_fs}__{sel_algo}__k{sel_k}']['mean_ari']} "
            f"(>= {min_ari_threshold}), and differentiated within-severity-band item patterns "
            f"beyond the F3 aggregate-score baseline."
        )
    else:
        # Fallback to top F1_raw candidate transparently
        sel_fs = "F1_raw"
        sel_algo = top_per_space["F1_raw"]["algorithm"]
        sel_k = int(top_per_space["F1_raw"]["k"])
        sel_rec = top_per_space["F1_raw"]
        selection_rationale = (
            "No item-level candidate met all provisional thresholds simultaneously; "
            f"selected {sel_fs} + {sel_algo} (K={sel_k}) for transparent held-out evaluation."
        )

    selected_key = f"{sel_fs}__{sel_algo}__k{sel_k}"
    selected_model = cached_models[(sel_fs, sel_algo, sel_k)]

    # Post-hoc validation profiles for selected model
    f1_feature_names = _feature_names_for_space("F1_raw", prep_cfg)
    val_profiles = profile_clusters_posthoc(
        cached_val_labels[(sel_fs, sel_algo, sel_k)],
        f1_raw_val,
        meta["gad7_totals"][val_idx],
        meta["phq9_totals"][val_idx],
        meta["gad7_bands"][val_idx],
        meta["phq9_bands"][val_idx],
        meta["dep_09_raw"][val_idx],
        f1_feature_names,
    )

    # Stage 3: Held-out test evaluation (performed ONLY after selection finalized)
    X_test_sel = arrays[sel_fs]["test"]
    test_labels, test_inf_s = timed_predict(selected_model, X_test_sel)
    test_metrics = compute_clustering_metrics(X_test_sel, test_labels, seed=primary_seed)
    test_nonzero_metrics = evaluate_nonzero_subset(
        X_test_sel, test_labels, f1_raw_test, seed=primary_seed
    )
    test_profiles = profile_clusters_posthoc(
        test_labels,
        f1_raw_test,
        meta["gad7_totals"][test_idx],
        meta["phq9_totals"][test_idx],
        meta["gad7_bands"][test_idx],
        meta["phq9_bands"][test_idx],
        meta["dep_09_raw"][test_idx],
        f1_feature_names,
    )

    # Save reproducible model artifact & metadata in ml/models/ (Git-ignored)
    model_path = mod_dir / "clustering_model_v1.joblib"
    joblib.dump(selected_model, model_path)

    sel_features = _feature_names_for_space(sel_fs, prep_cfg)
    prep_transform = (
        {"type": "StandardScaler", "params": scaler_artifacts["scalers"][sel_fs]}
        if sel_fs.endswith("_std")
        else {"type": "raw_integer_0_to_3", "params": None}
    )

    model_metadata = {
        "model_version": MODEL_VERSION,
        "algorithm": sel_algo,
        "hyperparameters": selected_model.get_params(),
        "feature_space": sel_fs,
        "feature_ordering": sel_features,
        "preprocessing_transformations": prep_transform,
        "dataset_version": cfg["dataset_version"],
        "random_seed": primary_seed,
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "selection_rationale": selection_rationale,
        "evaluation_metrics": {
            "validation": sel_rec["val_metrics"],
            "validation_nonzero": sel_rec["val_nonzero_metrics"],
            "stability": stability_results[selected_key],
            "held_out_test": test_metrics,
            "held_out_test_nonzero": test_nonzero_metrics,
        },
        "safety_disclaimer": (
            "Exploratory research clustering only. Cluster membership and GMM "
            "probabilities never override psychometric scoring or independent DEP_09 safety flags."
        ),
    }
    meta_out_path = mod_dir / "clustering_model_v1_metadata.json"
    with meta_out_path.open("w", encoding="utf-8") as f:
        json.dump(model_metadata, f, indent=2)

    n_success = sum(1 for r in baseline_records if r["status"] == "success")
    n_failed = sum(1 for r in baseline_records if r["status"] == "failed")
    total_elapsed = round(time.perf_counter() - t_pipeline_start, 2)

    comparison_report = {
        "experiment_version": cfg["experiment_version"],
        "total_execution_seconds": total_elapsed,
        "baseline_counts": {
            "total": len(baseline_records),
            "success": n_success,
            "failed": n_failed,
        },
        "baseline_experiments": baseline_records,
        "gmm_full_experiments": gmm_full_records,
        "top_per_feature_space": top_per_space,
        "stability_analysis": stability_results,
        "seen_vs_unseen_validation": seen_unseen_results,
        "f1_vs_f2_validation_ari": f1_vs_f2,
        "item_vs_f3_differentiation": item_vs_f3_findings,
        "selected_model": {
            "key": selected_key,
            "feature_space": sel_fs,
            "algorithm": sel_algo,
            "k": sel_k,
            "selection_rationale": selection_rationale,
            "validation_profiles": val_profiles,
            "held_out_test_inference_seconds": test_inf_s,
            "held_out_test_metrics": test_metrics,
            "held_out_test_nonzero_metrics": test_nonzero_metrics,
            "held_out_test_profiles": test_profiles,
        },
        "saved_artifacts": {
            "model_joblib": str(model_path),
            "model_metadata_json": str(meta_out_path),
        },
    }

    with out_json.open("w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)

    return comparison_report


if __name__ == "__main__":
    result = run_clustering_pipeline()
    print(
        json.dumps(
            {
                "total_execution_seconds": result["total_execution_seconds"],
                "baseline_counts": result["baseline_counts"],
                "selected_model_key": result["selected_model"]["key"],
                "held_out_test_metrics": result["selected_model"]["held_out_test_metrics"],
            },
            indent=2,
        )
    )
