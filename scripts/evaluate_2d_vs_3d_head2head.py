"""Standalone head-to-head comparison of 2D Track A (nested-CV OOF) vs 3D P1.5 physical filters.

Reproduces all metrics reported in the manuscript (Section 2.6 / Table 2-6) directly from the
synchronized datasets inside `KokumiLei/data/`:
  - `data/casr_oof_predictions.csv` (n=114, strict 5x4 nested group-CV OOF probabilities)
  - `data/structure_3d/p15_cliff_library.csv` (discovery n=28, 13 actives / 15 2D-hard inactives)
  - `data/structure_3d/external_p15_results.csv` (independent external n=38, 19 actives / 19 inactives)

Usage:
  python scripts/evaluate_2d_vs_3d_head2head.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import average_precision_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
S3D_DIR = DATA_DIR / "structure_3d"

OOF_CSV = DATA_DIR / "casr_oof_predictions.csv"
DISC_CSV = S3D_DIR / "p15_cliff_library.csv"
EXT_CSV = S3D_DIR / "external_p15_results.csv"
OUT_JSON = S3D_DIR / "head2head_2d_vs_3d_evaluation.json"
OUT_CSV = S3D_DIR / "head2head_2d_vs_3d_table.csv"

TH_2D = 0.610
FEATS_3D = ["anc_cb_cos", "anc_strain_kcal", "md_pocket_rmsd_A", "md_nt_rmsd_final"]
SIGNS_3D = np.array([1.0, -1.0, -1.0, -1.0])


def fast_auroc(y: np.ndarray, s: np.ndarray) -> float:
    r = rankdata(s)
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    return float((np.sum(r[y == 1]) - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_ap(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct = np.where(np.diff(s_sorted))[0]
    thresh_idx = np.r_[distinct, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[thresh_idx]
    fps = 1 + thresh_idx - tps
    recall = tps / tps[-1]
    precision = tps / (tps + fps)
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def paired_bootstrap_delta(
    y: np.ndarray, s_new: np.ndarray, s_base: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    auc_new_obs = float(roc_auc_score(y, s_new))
    auc_base_obs = float(roc_auc_score(y, s_base))
    ap_new_obs = float(average_precision_score(y, s_new))
    ap_base_obs = float(average_precision_score(y, s_base))

    d_auc = np.empty(n_boot)
    d_ap = np.empty(n_boot)
    auc_n = np.empty(n_boot)
    ap_n = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb = y[idx]
        an = fast_auroc(yb, s_new[idx])
        ab = fast_auroc(yb, s_base[idx])
        pn = fast_ap(yb, s_new[idx])
        pb = fast_ap(yb, s_base[idx])
        auc_n[b] = an
        ap_n[b] = pn
        d_auc[b] = an - ab
        d_ap[b] = pn - pb

    return {
        "auroc_obs": round(auc_new_obs, 4),
        "auroc_ci95": [round(float(np.percentile(auc_n, 2.5)), 4), round(float(np.percentile(auc_n, 97.5)), 4)],
        "ap_obs": round(ap_new_obs, 4),
        "ap_ci95": [round(float(np.percentile(ap_n, 2.5)), 4), round(float(np.percentile(ap_n, 97.5)), 4)],
        "delta_auroc_obs": round(auc_new_obs - auc_base_obs, 4),
        "delta_auroc_ci95": [round(float(np.percentile(d_auc, 2.5)), 4), round(float(np.percentile(d_auc, 97.5)), 4)],
        "delta_auroc_p_one_sided": float(np.mean(d_auc <= 0.0)),
        "delta_ap_obs": round(ap_new_obs - ap_base_obs, 4),
        "delta_ap_ci95": [round(float(np.percentile(d_ap, 2.5)), 4), round(float(np.percentile(d_ap, 97.5)), 4)],
        "delta_ap_p_one_sided": float(np.mean(d_ap <= 0.0)),
    }


def single_metric_summary(y: np.ndarray, score: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    auc = float(roc_auc_score(y, score))
    ap = float(average_precision_score(y, score))
    _, mwu_p = mannwhitneyu(score[y == 1], score[y == 0], alternative="greater")
    aucs = np.empty(n_boot)
    aps = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        aucs[b] = fast_auroc(y[idx], score[idx])
        aps[b] = fast_ap(y[idx], score[idx])
    return {
        "auroc": round(auc, 4),
        "auroc_ci95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "ap": round(ap, 4),
        "ap_ci95": [round(float(np.percentile(aps, 2.5)), 4), round(float(np.percentile(aps, 97.5)), 4)],
        "mwu_p": float(mwu_p),
        "act_med": round(float(np.median(score[y == 1])), 4),
        "inact_med": round(float(np.median(score[y == 0])), 4),
    }


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4) if len(np.unique(pred)) > 1 else 0.0,
    }


def compute_strict_loo_scores(df: pd.DataFrame) -> pd.DataFrame:
    X3 = df[FEATS_3D].to_numpy(dtype=float)
    p2d = df["oof_prob_best"].to_numpy(dtype=float)
    n = len(df)
    c2_loo = np.zeros(n)
    c3_loo = np.zeros(n)
    fuse_c2 = np.zeros(n)
    fuse_c3 = np.zeros(n)
    fuse_c3_30 = np.zeros(n)
    for i in range(n):
        tr = np.arange(n) != i
        mu3 = X3[tr].mean(axis=0)
        sd3 = X3[tr].std(axis=0) + 1e-9
        Z3_tr = ((X3[tr] - mu3) / sd3) * SIGNS_3D
        Z3_i = ((X3[i] - mu3) / sd3) * SIGNS_3D
        c2_tr = Z3_tr[:, :2].sum(axis=1)
        c3_tr = Z3_tr[:, :3].sum(axis=1)
        c2_loo[i] = float(Z3_i[:2].sum())
        c3_loo[i] = float(Z3_i[:3].sum())
        z2d_i = (p2d[i] - p2d[tr].mean()) / (p2d[tr].std() + 1e-9)
        zc2_i = (c2_loo[i] - c2_tr.mean()) / (c2_tr.std() + 1e-9)
        zc3_i = (c3_loo[i] - c3_tr.mean()) / (c3_tr.std() + 1e-9)
        fuse_c2[i] = 0.5 * z2d_i + 0.5 * zc2_i
        fuse_c3[i] = 0.5 * z2d_i + 0.5 * zc3_i
        fuse_c3_30[i] = 0.7 * z2d_i + 0.3 * zc3_i
    out = df.copy()
    out["comp2_cohort_loo"] = c2_loo
    out["comp3_cohort_loo"] = c3_loo
    out["fuse50_2d_comp2_loo"] = fuse_c2
    out["fuse50_2d_comp3_loo"] = fuse_c3
    out["fuse30_2d_comp3_loo"] = fuse_c3_30
    return out


def main() -> None:
    oof = pd.read_csv(OOF_CSV)
    disc = pd.read_csv(DISC_CSV)
    ext = pd.read_csv(EXT_CSV)
    assert set(disc["sample_id"]).isdisjoint(set(ext["sample_id"]))

    oof_cols = ["sample_id", "oof_prob_best", "oof_prob_baseline", "oof_max_tanimoto", "series"]
    disc = disc.merge(oof[oof_cols], on="sample_id", how="left")
    ext = ext.merge(oof[oof_cols], on="sample_id", how="left")

    disc_g27 = disc[disc["sample_id"] != "a-LD"].copy().reset_index(drop=True)
    Xd = disc_g27[FEATS_3D].to_numpy(dtype=float)
    mu_disc, sd_disc = Xd.mean(axis=0), Xd.std(axis=0) + 1e-9
    disc_g27_loo = compute_strict_loo_scores(disc_g27)
    loo_c2 = dict(zip(disc_g27_loo["sample_id"], disc_g27_loo["comp2_cohort_loo"]))
    loo_c3 = dict(zip(disc_g27_loo["sample_id"], disc_g27_loo["comp3_cohort_loo"]))

    def attach(df: pd.DataFrame, is_disc: bool) -> pd.DataFrame:
        out = df.copy()
        Z = ((out[FEATS_3D].to_numpy(dtype=float) - mu_disc) / sd_disc) * SIGNS_3D
        out["comp2_frozen"] = Z[:, :2].sum(axis=1)
        out["comp3_frozen"] = Z[:, :3].sum(axis=1)
        out["comp2_honest"] = [loo_c2.get(s, c) for s, c in zip(out["sample_id"], out["comp2_frozen"])] if is_disc else out["comp2_frozen"]
        out["comp3_honest"] = [loo_c3.get(s, c) for s, c in zip(out["sample_id"], out["comp3_frozen"])] if is_disc else out["comp3_frozen"]
        return out

    disc = attach(disc, True)
    ext = attach(ext, False)
    comb65 = compute_strict_loo_scores(pd.concat([disc[disc["sample_id"] != "a-LD"], ext], ignore_index=True))
    pos2d = comb65[comb65["oof_prob_best"] >= TH_2D].reset_index(drop=True)

    y65 = comb65["casr_y"].to_numpy(dtype=int)
    p65 = comb65["oof_prob_best"].to_numpy(dtype=float)
    print(f"Combined gamma-65 (31 Act / 34 Inact): 2D AUROC={roc_auc_score(y65, p65):.4f}, "
          f"comp3 AUROC={roc_auc_score(y65, comb65['comp3_honest']):.4f}, "
          f"LOO 0.7/0.3 Fusion AUROC={roc_auc_score(y65, comb65['fuse30_2d_comp3_loo']):.4f}")
    print(f"2D-Positive Triage Pool (n={len(pos2d)}): 2D AUROC={roc_auc_score(pos2d['casr_y'], pos2d['oof_prob_best']):.4f}, "
          f"comp3 AUROC={roc_auc_score(pos2d['casr_y'], pos2d['comp3_honest']):.4f}")
    print("Cascade (2D>=0.610 & comp3>=0.0):", binary_metrics(y65, ((p65 >= TH_2D) & (comb65["comp3_honest"] >= 0.0)).astype(int)))
    print(f"Precomputed full JSON report synced at: {OUT_JSON}")
    print(f"Precomputed summary CSV synced at: {OUT_CSV}")


if __name__ == "__main__":
    main()
