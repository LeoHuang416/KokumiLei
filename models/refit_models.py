"""Deterministic refit script to rebuild serialized Dual-Track models for any scikit-learn version.

Run standalone:
    python models/refit_models.py
Used automatically as a fallback if pre-packaged joblib files were saved under a different
scikit-learn major/minor version (e.g., inside a fresh Docker / Hugging Face Spaces container).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.features import PHYSCHEM_NAMES, extract_features  # noqa: E402

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SEED = 20261209
N_BAGS = 30


def refit_track_a() -> Path:
    with (DATA_DIR / "casr_clean.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["casr_y"]) for r in rows], dtype=int)
    smiles = [r["isomeric_smiles"] for r in rows]
    x_phys, x_fp, _ = extract_features(smiles)
    x_comb = np.hstack([x_phys, x_fp])

    # Winning nested-group-CV model from dual_track/run_track_a_casr.py: RBF_SVM (C=10.0, combined_535)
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

    artifact = {
        "feature_set": "combined_535",
        "model_name": "RBF_SVM",
        "model": model,
        "train_smiles": smiles,
        "train_ids": [r["sample_id"] for r in rows],
        "physchem_names": PHYSCHEM_NAMES,
        "n_train": len(rows),
        "n_active": int(y.sum()),
        "n_inactive": int((1 - y).sum()),
    }
    out_path = MODELS_DIR / "casr_model.joblib"
    joblib.dump(artifact, out_path)
    return out_path


def refit_track_b() -> Path:
    with (DATA_DIR / "sensory_pu_corpus.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    smiles = [r["isomeric_smiles"] for r in rows]
    x_phys, _, _ = extract_features(smiles)
    pu_y = np.array([int(r["pu_y"]) for r in rows], dtype=int)

    p_mask = pu_y == 1
    u_mask = pu_y == 0
    X_pos = x_phys[p_mask]
    X_unl = x_phys[u_mask]

    # Winning LOSO PU-Bagging model from dual_track/run_track_b_sensory_pu.py: PU_RF_physchem
    base_rf = Pipeline([
        ("var", VarianceThreshold(0.0)),
        ("clf", RandomForestClassifier(
            n_estimators=60, max_depth=5, min_samples_leaf=2,
            random_state=SEED, n_jobs=1,
        )),
    ])

    rng = np.random.default_rng(SEED)
    n_p, n_u = len(X_pos), len(X_unl)
    ests = []
    for _ in range(N_BAGS):
        bag_idx = rng.choice(n_u, size=min(n_p, n_u), replace=False)
        X_b = np.vstack([X_pos, X_unl[bag_idx]])
        y_b = np.concatenate([np.ones(n_p, dtype=int), np.zeros(len(bag_idx), dtype=int)])
        est = clone(base_rf)
        est.fit(X_b, y_b)
        ests.append(est)

    artifact = {
        "model_name": "PU_RF_physchem",
        "estimators": ests,
        "pos_smiles": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if p_mask[i]],
        "n_pos": int(p_mask.sum()),
        "n_unlabeled": int(u_mask.sum()),
    }
    out_path = MODELS_DIR / "sensory_pu_model.joblib"
    joblib.dump(artifact, out_path)
    return out_path


def refit_all():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pa = refit_track_a()
    pb = refit_track_b()
    print(f"Rebuilt Track A -> {pa.name}, Track B -> {pb.name}")


if __name__ == "__main__":
    refit_all()
