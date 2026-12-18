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
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem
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
    INTENSIVE_FEATURE_NAMES,
    PHYS_POS_NAMES,
    PHYSCHEM_NAMES,
    POS_FEATURE_NAMES,
    POS_SIDECHAIN_NAMES,
    extract_all_features,
    intensive_features_from_arrays,
    sidechain_pos_from_array,
)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SEED = 20261209
N_BAGS = 30

# Canonical 20 L-amino acids weighted by natural food-protein residue frequencies (exact mirror of dual_track)
AA20 = list("ACDEFGHIKLMNPQRSTVWY")
AA_FREQ = {
    "A": 0.075, "C": 0.015, "D": 0.055, "E": 0.070, "F": 0.040,
    "G": 0.070, "H": 0.025, "I": 0.055, "K": 0.060, "L": 0.095,
    "M": 0.022, "N": 0.043, "P": 0.050, "Q": 0.045, "R": 0.055,
    "S": 0.065, "T": 0.055, "V": 0.068, "W": 0.012, "Y": 0.025,
}
AA_PROBS = np.array([AA_FREQ[a] for a in AA20], dtype=float)
AA_PROBS /= AA_PROBS.sum()


def _make_gamma_glu_peptide_smiles(tail_seq: str) -> str:
    """Attach N-terminal L-gamma-Glu cleanly to any standard L-peptide sequence tail_seq."""
    tail_mol = Chem.MolFromSequence(tail_seq)
    if tail_mol is None:
        raise ValueError(f"Invalid tail sequence: {tail_seq}")
    glu = Chem.MolFromSmiles("N[C@@H](CCC(=O)[*])C(=O)O")
    combo = Chem.CombineMols(glu, tail_mol)
    rwc = Chem.RWMol(combo)
    dummy_idx = [a.GetIdx() for a in rwc.GetAtoms() if a.GetAtomicNum() == 0][0]
    gamma_c_idx = rwc.GetAtomWithIdx(dummy_idx).GetNeighbors()[0].GetIdx()
    tail_n_idx = glu.GetNumAtoms() + 0
    assert rwc.GetAtomWithIdx(tail_n_idx).GetAtomicNum() == 7, f"Unexpected N-term atom for {tail_seq}"
    rwc.AddBond(gamma_c_idx, tail_n_idx, Chem.BondType.SINGLE)
    rwc.RemoveAtom(dummy_idx)
    mol = rwc.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def _generate_matched_gamma_decoys(
    exclude_smiles: set[str],
    exclude_res: set[str],
    seed: int = SEED,
) -> list[dict]:
    """Exact mirror of dual_track/run_track_b_sensory_pu.py generate_matched_gamma_decoys()."""
    rng = np.random.default_rng(seed)
    seen_sm = set(exclude_smiles)
    seen_res = set(exclude_res)
    decoys: list[dict] = []

    got_l2 = 0
    for aa in AA20:
        res = "E" + aa
        if res in seen_res:
            continue
        sm = _make_gamma_glu_peptide_smiles(aa)
        if sm in seen_sm:
            continue
        seen_sm.add(sm)
        seen_res.add(res)
        decoys.append({"sample_id": f"decoy_g_2_{got_l2}", "residues": res, "residue_len": 2, "isomeric_smiles": sm})
        got_l2 += 1

    targets = {3: 250, 4: 150, 5: 30}
    for L, need in targets.items():
        tail_len = L - 1
        got = 0
        attempts = 0
        while got < need and attempts < need * 80:
            attempts += 1
            tail = "".join(rng.choice(AA20, size=tail_len, p=AA_PROBS))
            res = "E" + tail
            if res in seen_res:
                continue
            sm = _make_gamma_glu_peptide_smiles(tail)
            if sm in seen_sm:
                continue
            seen_sm.add(sm)
            seen_res.add(res)
            decoys.append({"sample_id": f"decoy_g_{L}_{got}", "residues": res, "residue_len": L, "isomeric_smiles": sm})
            got += 1
    return decoys


def _fit_pu_bagging(
    X_pos: np.ndarray,
    X_unl: np.ndarray,
    base_est,
    n_bags: int = N_BAGS,
    seed: int = SEED,
    pos_lens: np.ndarray | None = None,
    unl_lens: np.ndarray | None = None,
):
    """Exact mirror of dual_track/run_track_b_sensory_pu.py fit_pu_bagging()."""
    rng = np.random.default_rng(seed)
    n_p, n_u = len(X_pos), len(X_unl)
    oob_sum = np.zeros(n_u, dtype=float)
    oob_cnt = np.zeros(n_u, dtype=float)
    ests = []

    if pos_lens is not None and unl_lens is not None:
        len_to_u: dict[int, list[int]] = defaultdict(list)
        for idx_u, l in enumerate(unl_lens):
            len_to_u[int(l)].append(idx_u)
        pos_len_counts = Counter(int(l) for l in pos_lens)

    for _ in range(n_bags):
        if pos_lens is not None and unl_lens is not None:
            chosen: list[int] = []
            used: set[int] = set()
            for L, cnt in pos_len_counts.items():
                pool = [i for i in len_to_u.get(L, []) if i not in used]
                if len(pool) < cnt:
                    for d in (1, -1, 2, -2, 3, -3):
                        pool.extend([i for i in len_to_u.get(L + d, []) if i not in used])
                        if len(pool) >= cnt:
                            break
                if len(pool) >= cnt:
                    pick = rng.choice(pool, size=cnt, replace=False)
                else:
                    rem = [i for i in range(n_u) if i not in used]
                    pick = rng.choice(rem if len(rem) >= cnt else list(range(n_u)), size=cnt, replace=False)
                chosen.extend(int(i) for i in pick)
                used.update(int(i) for i in pick)
            bag_idx = np.array(chosen, dtype=int)
        else:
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

    oob_scores = np.zeros(n_u, dtype=float)
    for i in range(n_u):
        if oob_cnt[i] > 0:
            oob_scores[i] = oob_sum[i] / oob_cnt[i]
        else:
            oob_scores[i] = float(np.mean([e.predict_proba(X_unl[i : i + 1])[0, 1] for e in ests]))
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
    residues = [r["residues"] for r in rows]
    lens = np.array([int(r["residue_len"]) for r in rows], dtype=int)
    pu_y = np.array([int(r["pu_y"]) for r in rows], dtype=int)

    x_phys, x_pos, _, _ = extract_all_features(smiles)
    x_pos_sc = sidechain_pos_from_array(x_pos)
    x_int = intensive_features_from_arrays(x_phys, x_pos, residues)

    g_idx = PHYSCHEM_NAMES.index("gamma_glu_motif")
    is_gamma_smarts = (x_phys[:, g_idx] > 0.5).astype(int)

    p_mask = pu_y == 1
    u_mask = pu_y == 0
    pg_mask = p_mask & (is_gamma_smarts == 1)
    pa_mask = p_mask & (is_gamma_smarts == 0)
    ua_mask = u_mask & (is_gamma_smarts == 0)

    # Deterministic unseen natural L-gamma-Glu decoy background pool (L=2..5, n=431)
    decoys = _generate_matched_gamma_decoys(set(smiles), set(residues), seed=SEED)
    dec_smiles = [d["isomeric_smiles"] for d in decoys]
    dec_lens = np.array([d["residue_len"] for d in decoys], dtype=int)
    _, dec_pos, _, _ = extract_all_features(dec_smiles)
    dec_pos_sc = sidechain_pos_from_array(dec_pos)

    # Winning Deconfounded Dual-Stratum PU model from dual_track/run_track_b_sensory_pu.py:
    #   B-gamma: G3_MatchedGamma_PosSC_RF (pos_sidechain_32 vs matched natural L-gamma-Glu decoys)
    #   B-alpha: A3_LenMatched_Intensive28_RF (intensive_28 + exact length-stratified PU bagging)
    base_rf = Pipeline([
        ("var", VarianceThreshold(0.0)),
        ("clf", RandomForestClassifier(
            n_estimators=80, max_depth=5, min_samples_leaf=2,
            random_state=SEED, n_jobs=1,
        )),
    ])

    gamma_ests, oob_ug = _fit_pu_bagging(
        x_pos_sc[pg_mask], dec_pos_sc, base_rf, n_bags=N_BAGS, seed=SEED,
        pos_lens=lens[pg_mask], unl_lens=dec_lens,
    )
    alpha_ests, oob_ua = _fit_pu_bagging(
        x_int[pa_mask], x_int[ua_mask], base_rf, n_bags=N_BAGS, seed=SEED + 100,
        pos_lens=lens[pa_mask], unl_lens=lens[ua_mask],
    )

    artifact = {
        "model_name": "PU_Deconfounded_DualStratum",
        "gamma_model_id": "G3_MatchedGamma_PosSC_RF",
        "alpha_model_id": "A3_LenMatched_Intensive28_RF",
        "gamma_feature_set": "pos_sidechain_32",
        "alpha_feature_set": "intensive_28",
        "gamma_feature_names": POS_SIDECHAIN_NAMES,
        "alpha_feature_names": INTENSIVE_FEATURE_NAMES,
        "gamma_estimators": gamma_ests,
        "alpha_estimators": alpha_ests,
        "u_ref_gamma": oob_ug.astype(np.float64),
        "u_ref_gamma_lens": dec_lens.astype(np.int32),
        "u_ref_alpha": oob_ua.astype(np.float64),
        "u_ref_alpha_lens": lens[ua_mask].astype(np.int32),
        "pos_smiles": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if p_mask[i]],
        "pos_smiles_gamma": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if pg_mask[i]],
        "pos_smiles_alpha": [rows[i]["isomeric_smiles"] for i in range(len(rows)) if pa_mask[i]],
        "n_pos": int(p_mask.sum()),
        "n_pos_gamma": int(pg_mask.sum()),
        "n_pos_alpha": int(pa_mask.sum()),
        "n_unlabeled": int(u_mask.sum()),
        "n_gamma_decoys": int(len(decoys)),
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
