"""P1.5 Independent External Validation Cohort (n=38, zero overlap with 28-peptide discovery cohort).

Pre-specified zero-cherry-picking external cohort drawn strictly from unused Track A peptides:
  - Inactives (n=19): 100% of all remaining unused experimental hCaSR inactives in casr_clean.csv
      (4 D-isomers of EVG, 1 beta-Asp/beta-Ala length cliff, 1 Yamamoto 2020 alpha-EY,
       9 gamma-Glu-X-Gly P2 polar/charged/aromatic cliffs, 4 gamma-Glu-X P2 cliffs).
  - Actives (n=19): Deterministic length-matched unused experimental hCaSR actives:
      6 unused natural-AA gamma-Glu-X-Gly + 6 unused HEK-293 EC50 gamma-Glu-X-Gly
      + 7 unused natural-AA HEK-293 EC50 gamma-Glu-X.

Runs the exact same Stage A (N-term anchored docking) + Stage B (OpenMM AMBER ff14SB + OpenFF Sage 2.2.1/NAGL
+ TIP3P 10 ps tethered eq + 24 ps restrained-protein explicit-water relaxation + 4-comp OBC2 MM-GBSA) protocol
as the 28-peptide discovery cohort, writing cleanly into `external_validation/`.
Evaluates:
  1. Discovery-cohort Leave-One-Peptide-Out (LOO-CV) on comp3/comp4 & threshold calibration.
  2. External independent cohort (n=38) AUROC, MWU p, frozen-discovery comp3/comp4 AUROC,
     and frozen-discovery threshold Sensitivity / Specificity / Balanced Accuracy.
  3. External matched-pair Wilcoxon & sign tests.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openmm as mm
from openmm import app
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_anchored_cliff_docking as stage_a  # noqa: E402
import run_cliff_explicit_water_md as stage_b  # noqa: E402

CASR_CSV = HERE.parent / "data" / "casr_clean.csv"
DISC_CSV = HERE / "cliff_study" / "cliff_md_mmgbsa_results.csv"
EXT_DIR = HERE / "external_validation"
EXT_POSES = EXT_DIR / "anchored_poses"
EXT_TMP = EXT_DIR / "tmp_local"
EXT_MD = EXT_DIR / "md_results"

# Pre-specified 19 unused experimental hCaSR actives (zero overlap with cliff_study 28 peptides)
EXT_ACTIVE_IDS = [
    # 6 unused natural-AA gamma-Glu-X-Gly actives
    "KO076",   # g-ELG
    "KO127",   # g-ETG (EC50 2.8 uM)
    "KO143",   # g-EIG
    "KO249",   # g-ESG
    "KO262",   # g-EGG
    "g-EPG",   # g-EPG
    # 6 unused HEK-293 EC50 gamma-Glu-X-Gly actives
    "g-EAbuG",     # EC50 0.025 uM
    "KO149",       # g-E[Nva]G (EC50 0.0535 uM)
    "g-E[tLeu]G",  # EC50 0.0665 uM
    "g-E[Pen]G",   # EC50 0.195 uM
    "g-E[Aib]G",   # EC50 0.76 uM
    "g-E[Cle]G",   # EC50 1.0 uM
    # 7 unused natural-AA HEK-293 EC50 gamma-Glu-X actives
    "g-EC",    # EC50 0.31 uM
    "g-EL",    # EC50 5.07 uM
    "KO128",   # g-ET (EC50 6.97 uM)
    "KO144",   # g-EI (EC50 9.91 uM)
    "KO250",   # g-ES (EC50 11.0 uM)
    "g-EG",    # EC50 200 uM
    "g-EP",    # EC50 409 uM
]


def infer_ext_family(row: dict) -> str:
    if row["series"] == "D_isomer":
        return "Ext_Chirality_D"
    if row["sample_id"] in ("KO265", "LIT-β-Asp-Val-β-Ala"):
        return "Ext_Backbone_NonGamma"
    if row["series"] == "gamma_Glu_X_Gly":
        return "Ext_gGlu_X_Gly"
    return "Ext_gGlu_X"


def eval_frozen_and_loo(disc_rows: list[dict], ext_rows: list[dict]) -> dict:
    """Compute Discovery LOO-CV and strictly frozen-parameter External (n=38) evaluation."""
    disc_g27 = [r for r in disc_rows if r["sample_id"] != "a-LD"]
    feats = ["anc_cb_cos", "anc_strain_kcal", "md_pocket_rmsd_A", "md_nt_rmsd_final"]
    # Higher is better after applying signs: +Cbeta, -Strain, -Pocket, -Drift
    signs = np.array([1.0, -1.0, -1.0, -1.0])

    Xd = np.array([[float(r[k]) for k in feats] for r in disc_g27], dtype=float)
    yd = np.array([int(r["casr_y"]) for r in disc_g27], dtype=int)

    # 1. Discovery LOO-CV (zero leakage inside gamma-27)
    loo_c3 = np.zeros(len(disc_g27))
    loo_c4 = np.zeros(len(disc_g27))
    loo_pred_c3 = np.zeros(len(disc_g27), dtype=int)
    for i in range(len(disc_g27)):
        tr = np.arange(len(disc_g27)) != i
        mu = Xd[tr].mean(axis=0)
        sd = Xd[tr].std(axis=0) + 1e-9
        Ztr = ((Xd[tr] - mu) / sd) * signs
        c3_tr = Ztr[:, :3].sum(axis=1)
        # Pick threshold on training fold only by max balanced accuracy
        cand_th = np.unique(c3_tr)
        best_th, best_ba = 0.0, -1.0
        for th in cand_th:
            pred = (c3_tr >= th).astype(int)
            sens = np.mean(pred[yd[tr] == 1] == 1)
            spec = np.mean(pred[yd[tr] == 0] == 0)
            ba = 0.5 * (sens + spec)
            if ba > best_ba:
                best_ba, best_th = ba, float(th)
        zi = ((Xd[i] - mu) / sd) * signs
        loo_c3[i] = float(zi[:3].sum())
        loo_c4[i] = float(zi.sum())
        loo_pred_c3[i] = int(loo_c3[i] >= best_th)

    loo_sens = float(np.mean(loo_pred_c3[yd == 1] == 1))
    loo_spec = float(np.mean(loo_pred_c3[yd == 0] == 0))
    _, p_loo3 = mannwhitneyu(loo_c3[yd == 1], loo_c3[yd == 0], alternative="greater")
    _, p_loo4 = mannwhitneyu(loo_c4[yd == 1], loo_c4[yd == 0], alternative="greater")

    # Fit frozen discovery parameters on full gamma-27 ONLY (never touches external!)
    mu_disc = Xd.mean(axis=0)
    sd_disc = Xd.std(axis=0) + 1e-9
    Zd_all = ((Xd - mu_disc) / sd_disc) * signs
    c3_disc = Zd_all[:, :3].sum(axis=1)
    best_th_disc, best_ba_disc = 0.0, -1.0
    for th in np.unique(c3_disc):
        pred = (c3_disc >= th).astype(int)
        ba = 0.5 * (np.mean(pred[yd == 1] == 1) + np.mean(pred[yd == 0] == 0))
        if ba > best_ba_disc:
            best_ba_disc, best_th_disc = ba, float(th)

    # Evaluate frozen 4-absolute-threshold rule on discovery gamma-27 for full transparency
    def eval_abs4(sub_rows):
        y = np.array([int(r["casr_y"]) for r in sub_rows], dtype=int)
        flagged = np.array([
            (float(r["anc_cb_cos"]) < 0.95)
            or (float(r["anc_strain_kcal"]) > 18.0)
            or (float(r["md_pocket_rmsd_A"]) > 1.08)
            or (float(r["md_nt_rmsd_final"]) > 1.0)
            for r in sub_rows
        ], dtype=bool)
        sens = float(np.mean(~flagged[y == 1]))
        spec = float(np.mean(flagged[y == 0]))
        return {
            "n_act": int(np.sum(y == 1)),
            "act_pass": int(np.sum(~flagged[y == 1])),
            "sensitivity": round(sens, 4),
            "n_inact": int(np.sum(y == 0)),
            "inact_caught": int(np.sum(flagged[y == 0])),
            "specificity": round(spec, 4),
            "balanced_acc": round(0.5 * (sens + spec), 4),
        }

    # 2. Evaluate strictly frozen metrics & rules on External cohort (all 38 & gamma-only 34)
    def eval_external_subset(sub_rows: list[dict], label: str) -> dict:
        Xe = np.array([[float(r[k]) for k in feats] for r in sub_rows], dtype=float)
        ye = np.array([int(r["casr_y"]) for r in sub_rows], dtype=int)
        Ze = ((Xe - mu_disc) / sd_disc) * signs
        c3_e = Ze[:, :3].sum(axis=1)
        c4_e = Ze.sum(axis=1)

        per_metric = {}
        for k, lb, desc in [
            ("dG_MMGBSA_kcal", True, "StageB Raw MM-GBSA"),
            ("dG_plus_strain", True, "StageB MM-GBSA + Strain"),
            ("anc_cb_cos", False, "StageA Anchored Cbeta cos"),
            ("anc_strain_kcal", True, "StageA Anchored Strain"),
            ("md_pocket_rmsd_A", True, "StageB Pocket Distortion"),
            ("md_nt_rmsd_final", True, "StageB Final N-term Drift"),
        ]:
            vals = np.array([
                (float(r["dG_MMGBSA_kcal"]) + float(r["anc_strain_kcal"])) if k == "dG_plus_strain" else float(r[k])
                for r in sub_rows
            ])
            sc = -vals if lb else vals
            auc = float(roc_auc_score(ye, sc))
            _, p = mannwhitneyu(sc[ye == 1], sc[ye == 0], alternative="greater")
            per_metric[k] = {
                "desc": desc,
                "auroc": round(auc, 4),
                "mwu_p": float(p),
                "act_med": round(float(np.median(vals[ye == 1])), 3),
                "inact_med": round(float(np.median(vals[ye == 0])), 3),
            }

        for cname, cvals in [("comp3_frozen_disc", c3_e), ("comp4_frozen_disc", c4_e)]:
            auc = float(roc_auc_score(ye, cvals))
            _, p = mannwhitneyu(cvals[ye == 1], cvals[ye == 0], alternative="greater")
            per_metric[cname] = {
                "desc": f"{cname} (frozen discovery mu/sd)",
                "auroc": round(auc, 4),
                "mwu_p": float(p),
                "act_med": round(float(np.median(cvals[ye == 1])), 3),
                "inact_med": round(float(np.median(cvals[ye == 0])), 3),
            }

        pred_c3 = (c3_e >= best_th_disc).astype(int)
        sens_c3 = float(np.mean(pred_c3[ye == 1] == 1))
        spec_c3 = float(np.mean(pred_c3[ye == 0] == 0))
        return {
            "label": label,
            "n_total": int(len(ye)),
            "n_active": int(ye.sum()),
            "n_inactive": int((1 - ye).sum()),
            "metrics": per_metric,
            "frozen_abs4_rule": eval_abs4(sub_rows),
            "frozen_comp3_threshold_rule": {
                "threshold_from_disc": round(best_th_disc, 4),
                "act_pass": int(np.sum(pred_c3[ye == 1] == 1)),
                "n_act": int(ye.sum()),
                "sensitivity": round(sens_c3, 4),
                "inact_caught": int(np.sum(pred_c3[ye == 0] == 0)),
                "n_inact": int((1 - ye).sum()),
                "specificity": round(spec_c3, 4),
                "balanced_acc": round(0.5 * (sens_c3 + spec_c3), 4),
            },
        }

    # 3. External matched pairs (purely untouched external inactives vs homologous external actives!)
    by_ext = {r["sample_id"]: r for r in ext_rows}
    by_disc = {r["sample_id"]: r for r in disc_rows}
    ext_pairs_spec = [
        # Pure external pairs (both active and inactive are 100% unseen external!)
        ("KO076", "g-EDG", "P2 anionic (g-ELG -> g-EDG)", True),
        ("KO076", "g-EEG", "P2 anionic (g-ELG -> g-EEG)", True),
        ("KO076", "g-EFG", "P2 aromatic (g-ELG -> g-EFG)", True),
        ("KO076", "g-EHG", "P2 aromatic/polar (g-ELG -> g-EHG)", True),
        ("KO076", "g-EKG", "P2 cationic (g-ELG -> g-EKG)", True),
        ("KO076", "g-ENG", "P2 polar (g-ELG -> g-ENG)", True),
        ("KO076", "g-EQG", "P2 polar (g-ELG -> g-EQG)", True),
        ("KO076", "g-ERG", "P2 cationic (g-ELG -> g-ERG)", True),
        ("KO076", "g-EYG", "P2 aromatic (g-ELG -> g-EYG)", True),
        ("g-EL", "g-EE", "P2 anionic (g-EL -> g-EE)", True),
        ("g-EL", "g-EF", "P2 aromatic (g-EL -> g-EF)", True),
        ("g-EL", "g-EH", "P2 aromatic/polar (g-EL -> g-EH)", True),
        ("g-EL", "KO218", "P2 cationic (g-EL -> g-ER)", True),
        # External chirality & backbone inactives paired against exact parent g-EVG
        ("g-EVG", "g-dE-V-G", "P1 chirality (g-EVG -> g-dE-V-G)", False),
        ("g-EVG", "g-dE-dV-G", "P1+P2 chirality (g-EVG -> g-dE-dV-G)", False),
        ("g-EVG", "a-dE-V-G", "P1 alpha+D (g-EVG -> a-dE-V-G)", False),
        ("g-EVG", "a-dE-dV-G", "P1+P2 alpha+DD (g-EVG -> a-dE-dV-G)", False),
        ("g-EVG", "LIT-β-Asp-Val-β-Ala", "P1+P3 length (g-EVG -> βD-V-βA)", False),
    ]
    pair_out = []
    for act_id, ina_id, desc, pure_ext in ext_pairs_spec:
        ra = by_ext[act_id] if act_id in by_ext else by_disc[act_id]
        rb = by_ext[ina_id]
        # Frozen comp3 scores
        za = ((np.array([float(ra[k]) for k in feats]) - mu_disc) / sd_disc) * signs
        zb = ((np.array([float(rb[k]) for k in feats]) - mu_disc) / sd_disc) * signs
        pair_out.append({
            "active": act_id,
            "inactive": ina_id,
            "mechanism": desc,
            "both_external": pure_ext,
            "d_cb": round(float(ra["anc_cb_cos"]) - float(rb["anc_cb_cos"]), 4),
            "d_strain": round(float(rb["anc_strain_kcal"]) - float(ra["anc_strain_kcal"]), 3),
            "d_pkt": round(float(rb["md_pocket_rmsd_A"]) - float(ra["md_pocket_rmsd_A"]), 4),
            "d_ntF": round(float(rb["md_nt_rmsd_final"]) - float(ra["md_nt_rmsd_final"]), 4),
            "d_comp3": round(float(za[:3].sum() - zb[:3].sum()), 4),
        })

    def pair_wilcoxon(plist):
        res_p = {}
        for col in ("d_cb", "d_strain", "d_pkt", "d_ntF", "d_comp3"):
            arr = np.array([p[col] for p in plist], dtype=float)
            pos_cnt = int(np.sum(arr > 0))
            nz = arr[arr != 0]
            w_stat, w_p = wilcoxon(nz, alternative="greater") if len(nz) else (0.0, 1.0)
            res_p[col] = {
                "n_pairs": len(arr),
                "n_correct_dir": pos_cnt,
                "median_delta": round(float(np.median(arr)), 4),
                "wilcoxon_W": float(w_stat),
                "wilcoxon_p": float(w_p),
            }
        return res_p

    # Also test full Track A pooled (discovery 27 + external 38 = 65 peptides!)
    ext_gamma34 = [r for r in ext_rows if r["sample_id"] not in ("KO265", "LIT-β-Asp-Val-β-Ala", "a-dE-V-G", "a-dE-dV-G")]

    return {
        "discovery_gamma27_loo": {
            "n": len(disc_g27),
            "loo_comp3_auroc": round(float(roc_auc_score(yd, loo_c3)), 4),
            "loo_comp3_mwu_p": float(p_loo3),
            "loo_comp4_auroc": round(float(roc_auc_score(yd, loo_c4)), 4),
            "loo_comp4_mwu_p": float(p_loo4),
            "loo_comp3_youden_sens": round(loo_sens, 4),
            "loo_comp3_youden_spec": round(loo_spec, 4),
            "loo_comp3_youden_bal_acc": round(0.5 * (loo_sens + loo_spec), 4),
            "frozen_abs4_on_discovery": eval_abs4(disc_g27),
            "frozen_disc_mu": [round(float(x), 4) for x in mu_disc],
            "frozen_disc_sd": [round(float(x), 4) for x in sd_disc],
            "frozen_disc_comp3_th": round(best_th_disc, 4),
        },
        "external_all38": eval_external_subset(ext_rows, "External Independent Cohort (n=38: 19 Act vs 19 Inact)"),
        "external_gamma34": eval_external_subset(ext_gamma34, "External Gamma-Linked Subset (n=34: 19 Act vs 15 Inact)"),
        "external_matched_pairs_all18": pair_wilcoxon(pair_out),
        "external_matched_pairs_pure13": pair_wilcoxon([p for p in pair_out if p["both_external"]]),
        "external_pair_details": pair_out,
    }


def main():
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    EXT_POSES.mkdir(parents=True, exist_ok=True)
    EXT_TMP.mkdir(parents=True, exist_ok=True)
    EXT_MD.mkdir(parents=True, exist_ok=True)

    # Redirect Stage A & Stage B output dirs cleanly to external_validation/
    stage_a.POSES_DIR = EXT_POSES
    stage_a.TMP_DIR = EXT_TMP
    stage_b.POSES_DIR = EXT_POSES
    stage_b.MD_DIR = EXT_MD

    with CASR_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        by_sid = {r["sample_id"]: r for r in csv.DictReader(f)}
    with DISC_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        disc_rows = list(csv.DictReader(f))
    used_sids = {r["sample_id"] for r in disc_rows}

    ext_inact_ids = sorted([sid for sid, r in by_sid.items() if int(r["casr_y"]) == 0 and sid not in used_sids])
    assert len(ext_inact_ids) == 19, f"Expected 19 unused inactives, got {len(ext_inact_ids)}"
    assert len(EXT_ACTIVE_IDS) == 19
    assert not (set(EXT_ACTIVE_IDS) & used_sids)
    all_ext_ids = ext_inact_ids + EXT_ACTIVE_IDS

    # --- STAGE A: Anchored Docking (resume-friendly) ---
    anc_csv = EXT_DIR / "external_anchored_docking_results.csv"
    if anc_csv.exists():
        with anc_csv.open("r", encoding="utf-8-sig", newline="") as f:
            anc_rows = list(csv.DictReader(f))
        if len(anc_rows) == len(all_ext_ids):
            print(f"[Stage A] Loaded existing {len(anc_rows)} external anchored docking rows.", flush=True)
        else:
            anc_rows = []
    else:
        anc_rows = []

    if not anc_rows:
        pockets = json.loads((stage_a.PREP_DIR / "pockets_config.json").read_text(encoding="utf-8"))
        trp_map = {
            "5K5S_VFT_TRP": stage_a.load_trp_anchor_frame(stage_a.PREP_DIR / "native_5K5S_TRP.pdb"),
            "7M3G_VFT_TRP": stage_a.load_trp_anchor_frame(stage_a.PREP_DIR / "native_7M3G_TRP.pdb"),
        }
        rec_xyz_map = {
            "5K5S_VFT_TRP": stage_a.load_receptor_heavy_xyz(stage_a.PREP_DIR / "5K5S_chainA.pdb", np.array(pockets["5K5S_VFT_TRP"]["center"])),
            "7M3G_VFT_TRP": stage_a.load_receptor_heavy_xyz(stage_a.PREP_DIR / "7M3G_chainA.pdb", np.array(pockets["7M3G_VFT_TRP"]["center"])),
        }
        tasks = []
        for idx, sid in enumerate(all_ext_ids):
            r = by_sid[sid]
            tag = f"ext_{idx:02d}"
            fam = infer_ext_family(r)
            role = "Ext_Inactive" if int(r["casr_y"]) == 0 else "Ext_Active"
            tasks.append((tag, r, fam, role))

        t0 = time.perf_counter()
        print(f"[Stage A] Running N-terminal Anchored Docking on {len(tasks)} external peptides...", flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(stage_a.process_one_peptide, tag, r, fam, role, pockets, rec_xyz_map, trp_map) for tag, r, fam, role in tasks]
            for fut in futs:
                res = fut.result()
                anc_rows.append(res)
                print(
                    f"  [Stage A done] {res['cliff_tag']} {res['sample_id']:20s} (y={res['casr_y']}) | "
                    f"CB={res['ens_cb_cos']:+.3f} strain={res['ens_anc_strain']:5.2f} ancRet={res['ens_anc_retained']:.2f}",
                    flush=True,
                )
        anc_rows.sort(key=lambda d: d["cliff_tag"])
        with anc_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(anc_rows[0].keys()))
            w.writeheader()
            w.writerows(anc_rows)
        print(f"[Stage A] Finished {len(anc_rows)} peptides in {time.perf_counter()-t0:.1f}s.", flush=True)

    # --- STAGE B: Explicit-Water Induced-Fit Relaxation (10 ps eq + 24 ps) + OBC2 MM-GBSA ---
    trp_ref = stage_b.load_trp_5k5s()
    rec_top, rec_pos = stage_b.build_clean_5k5s_vft()
    plat = mm.Platform.getPlatformByName("OpenCL")
    props = {"OpenCLPlatformIndex": "0", "OpenCLDeviceIndex": "0", "Precision": "mixed"}
    ff_rec_only = app.ForceField("amber14/protein.ff14SB.xml")
    rec_ctx_pair = stage_b.build_4comp_gbsa_contexts(ff_rec_only, rec_top, plat, props)

    t_md = time.perf_counter()
    print(f"\n[Stage B] Running GPU OpenMM Explicit-Water Relaxation (10 ps eq + 24 ps) on {len(anc_rows)} external peptides...", flush=True)
    md_results = []
    for i, r in enumerate(anc_rows):
        res = stage_b.run_one_md_mmgbsa(r, rec_top, rec_pos, rec_ctx_pair, trp_ref, plat, props)
        md_results.append(res)
        print(
            f"  [Stage B {i+1:2d}/{len(anc_rows)}] {res['sample_id']:20s} (y={res['casr_y']}, {res['cliff_family']:21s}) | "
            f"MMGBSA={res['dG_MMGBSA_kcal']:+6.2f} pkt={res['md_pocket_rmsd_A']:.3f}A ntF={res['md_nt_rmsd_final']:.3f}A ({res['elapsed_s']:.0f}s)",
            flush=True,
        )
    del rec_ctx_pair
    print(f"[Stage B] Finished all {len(md_results)} external peptides in {time.perf_counter()-t_md:.1f}s.", flush=True)

    anc_by_tag = {r["cliff_tag"]: r for r in anc_rows}
    merged = []
    for res in md_results:
        ar = anc_by_tag[res["cliff_tag"]]
        merged.append({
            **res,
            "anc_cb_cos": float(ar["ens_cb_cos"]),
            "anc_clash_free24": float(ar["ens_clash_free24"]),
            "anc_retained": float(ar["ens_anc_retained"]),
            "anc_vina": float(ar["ens_anc_vina"]),
            "anc_vinardo": float(ar["ens_anc_vinardo"]),
            "anc_strain_kcal": float(ar["ens_anc_strain"]),
        })

    out_csv = EXT_DIR / "external_p15_results.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(merged[0].keys()))
        w.writeheader()
        w.writerows(merged)

    summary = eval_frozen_and_loo(disc_rows, merged)
    out_json = EXT_DIR / "external_p15_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== EXTERNAL VALIDATION & DISCOVERY LOO SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
