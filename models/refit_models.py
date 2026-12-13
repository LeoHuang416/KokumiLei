"""Deterministic refit script to rebuild serialized Dual-Track models for any scikit-learn version.

Run standalone:
    python models/refit_models.py
Used automatically as a fallback if pre-packaged joblib files were saved under a different
scikit-learn major/minor version (e.g., inside a fresh Docker / Hugging Face Spaces container).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import (  # noqa: E402
    PHYS_POS_NAMES,
    PHYSCHEM_NAMES,
    POS_FEATURE_NAMES,
    extract_all_features,
)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SEED = 20261209
N_BAGS = 30


def _fit_pu_bagging(X_pos: np.ndarray, X_unl: np.ndarray, base_est, n_bags: int = N_BAGS, seed: int = SEED):
    """Exact mirror of dual_track/run_track_b_sensory_pu.py fit_pu_bagging()."""
    rng = np.random.default_rng(seed)
    n_p, n_u = len(X_pos), len(X_unl)
    oob_sum = np.zeros(n_u, dtype=float)
    oob_cnt = np.zeros(n_u, dtype=float)
    ests = []
    for _ in range(n_bags):
        bag_idx = rng.choice(n_u, size=min(n_p, n_u), replace=False)
        in_bag = np.zeros(n_u, dtype=bool)
        in_bag[bag_idx] = True
        X_b = np.vstack([X_pos, X_unl[bag_idx]])
        y_b = np.concatenate([np.ones(n_p, dtype=int), np.zeros(len(bag_idx), dtype=int)])
        est = clone(base_est)
        est.fit(X_b, y_b)
        ests.append(est)
        oob_mask = ~in_bag
        if np.any(oob_mask):
            oob_sum[oob_mask] += est.predict_proba(X_unl[oob_mask])[:, 1]
            oob_cnt[oob_mask] += 1.0
    oob_scores = np.divide(oob_sum, np.maximum(oob_cnt, 1.0))
    return ests, oob_scores


def refit_track_a() -> Path:
    with (DATA_DIR / "casr_clean.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["casr_y"]) for r in rows], dtype=int)
    smiles = [r["isomeric_smiles"] for r in rows]
    x_phys, x_pos, x_fp, _ = extract_all_features(smiles)
    x_comb = np.hstack([x_phys, x_pos, x_fp])

    # Winning nested-group-CV model from dual_track/run_track_a_casr.py: RBF_SVM (C=10.0, combined_571)
    model = Pipeline([
        ("var", VarianceThreshold(0.0)),
        ("scale", RobustScaler()),
        ("clf", CalibratedClassifierCV(
            SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED),
            cv=3,
            ensemble=False,
        )),
    ])
    model.fit(x_comb, y)

    cal_th = 0.61
    eval_path = DATA_DIR / "casr_evaluation.json"
    if eval_path.exists():
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            cal_th = round(float(ev.get("winner", {}).get("calibrated_threshold_mean", 0.61)), 3)
        except Exception:
            pass

    artifact = {
        "feature_set": "combined_571",
        "model_name": "RBF_SVM",
        "model": model,
        "calibrated_threshold": cal_th,
        "train_smiles": smiles,
        "train_ids": [r["sample_id"] for r in rows],
        "physchem_names": PHYSCHEM_NAMES,
        "pos_feature_names": POS_FEATURE_NAMES,
        "n_train": len(rows),
        "n_active": int(y.sum()),
        "n_inactive": int((1 - y).sum()),
    }
    out_path = MODELS_DIR / "casr_model.joblib"
    joblib.dump(artifact, out_path)
    return out_path


def refit_track_a_pec50() -> Path | None:
    ec50_path = DATA_DIR / "casr_ec50.csv"
    if not ec50_path.exists():
        return None
    with ec50_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("assay_cohort") == "Ajinomoto_HEK293"]
    if not rows:
        return None

    smiles = [r["isomeric_smiles"] for r in rows]
    y = np.array([float(r["pec50"]) for r in rows], dtype=float)
    x_phys, x_pos, _, _ = extract_all_features(smiles)
    x_phys_pos = np.hstack([x_phys, x_pos])

    # Winning GroupKFold pEC50 model from dual_track/run_track_a_pec50.py: ExtraTrees (phys_pos_59)
    reg = Pipeline([
        ("var", VarianceThreshold(0.0)),
        ("reg", ExtraTreesRegressor(
            n_estimators=150, max_depth=6, min_samples_leaf=2,
            random_state=SEED, n_jobs=1,
        )),
    ])
    reg.fit(x_phys_pos, y)

    artifact = {
        "feature_set": "phys_pos_59",
        "model_name": "ExtraTrees",
        "model": reg,
        "train_smiles": smiles,
        "train_ids": [r["sample_id"] for r in rows],
        "n_train": len(rows),
        "feature_names": PHYS_POS_NAMES,
    }
    out_path = MODELS_DIR / "casr_pec50_model.joblib"
    joblib.dump(artifact, out_path)
    return out_path


def refit_track_b() -> Path:
    with (DATA_DIR / "sensory_pu_corpus.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    smiles = [r["isomeric_smiles"] for r in rows]
    x_phys, x_pos, _, _ = extract_all_features(smiles)
    x_phys_pos = np.hstack([x_phys, x_pos])
    pu_y = np.array([int(r["pu_y"]) for r in rows], dtype=int)

    g_idx = PHYSCHEM_NAMES.index("gamma_glu_motif")
    is_gamma_smarts = (x_phys[:, g_idx] > 0.5).astype(int)

    p_mask = pu_y == 1
    u_mask = pu_y == 0
    pg_mask = p_mask & (is_gamma_smarts == 1)
    pa_mask = p_mask & (is_gamma_smarts == 0)
    ua_mask = u_mask & (is_gamma_smarts == 0)

    # Winning LOSO PU-Bagging model from dual_track/run_track_b_sensory_pu.py: PU_Decoupled_DualStratum
    base_rf = Pipeline([
        ("var", VarianceThreshold(0.0)),
        ("clf", RandomForestClassifier(
            n_estimators=80, max_depth=5, min_samples_leaf=2,
            random_state=SEED, n_jobs=1,
        )),
    ])

    gamma_ests, oob_ug = _fit_pu_bagging(x_phys_pos[pg_mask], x_phys_pos[u_mask], base_rf, n_bags=N_BAGS, seed=SEED)
    alpha_ests, oob_ua = _fit_pu_bagging(x_phys[pa_mask], x_phys[ua_mask], base_rf, n_bags=N_BAGS, seed=SEED + 100)
    u_is_gamma = is_gamma_smarts[u_mask] == 1
    oob_ug_within = oob_ug[u_is_gamma]

    artifact = {
        "model_name": "PU_Decoupled_DualStratum",
        "gamma_feature_set": "phys_pos_59",
        "alpha_feature_set": "physchem_23",
        "gamma_estimators": gamma_ests,
        "alpha_estimators": alpha_ests,
        "u_ref_gamma": oob_ug.astype(np.float64),
        "u_ref_gamma_within": oob_ug_within.astype(np.float64),
        "u_ref_alpha": oob_ua.astype(np.float64),
        "pos_smiles": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if p_mask[i]],
        "pos_smiles_gamma": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if pg_mask[i]],
        "pos_smiles_alpha": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if pa_mask[i]],
        "n_pos": int(p_mask.sum()),
        "n_pos_gamma": int(pg_mask.sum()),
        "n_pos_alpha": int(pa_mask.sum()),
        "n_unlabeled": int(u_mask.sum()),
        "n_unlabeled_gamma": int(u_is_gamma.sum()),
        "n_unlabeled_alpha": int(ua_mask.sum()),
    }
    out_path = MODELS_DIR / "sensory_pu_model.joblib"
    joblib.dump(artifact, out_path)
    return out_path


def refit_all():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pa = refit_track_a()
    pq = refit_track_a_pec50()
    pb = refit_track_b()
    q_msg = f", Track A-Quant -> {pq.name}" if pq else ""
    print(f"Rebuilt Track A -> {pa.name}{q_msg}, Track B -> {pb.name}")


if __name__ == "__main__":
    refit_all()
