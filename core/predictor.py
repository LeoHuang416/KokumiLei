"""Dual-Track Kokumi prediction engine, applicability domain, curated evidence lookup, and 2D SVG renderer."""
from __future__ import annotations

import csv
import json
import re
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from core.features import (
    PHYSCHEM_NAMES,
    POS_FEATURE_NAMES,
    SMARTS,
    canonical_smiles,
    extract_all_features,
    extract_all_features_from_mols,
    intensive_features_from_arrays,
    max_tanimoto,
    sidechain_pos_from_array,
)
from core.peptide_parser import ParsedStructure, parse_peptide, parse_smiles_input

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Track A & B decision thresholds (matching dual_track/run_track_b_sensory_pu.py)
CASR_PROB_THRESHOLD = 0.65
CASR_BORDERLINE_PROB_THRESHOLD = 0.80  # Stricter prob cutoff (above SVM-571 far-field asymptote ~0.775) for amber AD
CASR_AD_TANIMOTO_IN_DOMAIN = 0.55
CASR_AD_TANIMOTO_BORDERLINE = 0.40
CASR_AD_MAX_RESIDUES = 5
CASR_AD_MAX_MW_SMILES = 680.0
SENSORY_PU_TOP_PCT = 0.85  # Top-15% of unlabeled background corpus


def _clean_dois(raw: str) -> list[str]:
    if not raw:
        return []
    seen: list[str] = []
    for part in raw.split("|"):
        p = part.strip()
        if not p:
            continue
        # Normalize bare DOI vs https://doi.org/...
        norm = re.sub(r"^https?://doi\.org/", "", p, flags=re.IGNORECASE)
        if norm not in seen:
            seen.append(norm)
    return seen


def render_mol_svg(mol: Chem.Mol, width: int = 440, height: int = 250) -> str:
    """Render clean publication-grade 2D SVG with stereo wedges and subtle gamma-Glu highlight."""
    mol_copy = Chem.Mol(mol)
    try:
        rdDepictor.SetPreferCoordGen(True)
    except Exception:
        pass
    rdDepictor.Compute2DCoords(mol_copy)

    # Identify gamma-glutamyl substructure for gentle steel-blue academic highlight
    gamma_pat = SMARTS["gamma_glu_motif"]
    highlight_atoms: list[int] = []
    highlight_bonds: list[int] = []
    if gamma_pat is not None:
        matches = mol_copy.GetSubstructMatches(gamma_pat)
        atom_set: set[int] = set()
        bond_set: set[int] = set()
        for match in matches:
            atom_set.update(match)
            for bond in gamma_pat.GetBonds():
                a1 = match[bond.GetBeginAtomIdx()]
                a2 = match[bond.GetEndAtomIdx()]
                b = mol_copy.GetBondBetweenAtoms(a1, a2)
                if b is not None:
                    bond_set.add(b.GetIdx())
        highlight_atoms = sorted(atom_set)
        highlight_bonds = sorted(bond_set)

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.65
    opts.padding = 0.08
    opts.fixedBondLength = 28.0
    opts.minFontSize = 11
    opts.maxFontSize = 16
    opts.highlightBondWidthMultiplier = 6
    opts.setHighlightColour((0.114, 0.306, 0.537, 0.22))  # Academic navy highlight

    rdMolDraw2D.PrepareMolForDrawing(mol_copy, kekulize=True, addChiralHs=False)
    if highlight_atoms:
        atom_colors = {a: (0.114, 0.306, 0.537, 0.22) for a in highlight_atoms}
        bond_colors = {b: (0.114, 0.306, 0.537, 0.28) for b in highlight_bonds}
        drawer.DrawMolecule(
            mol_copy,
            highlightAtoms=highlight_atoms,
            highlightAtomColors=atom_colors,
            highlightBonds=highlight_bonds,
            highlightBondColors=bond_colors,
        )
    else:
        drawer.DrawMolecule(mol_copy)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # Make responsive inside container
    svg = re.sub(r"width='[^']+'", "width='100%'", svg, count=1)
    svg = re.sub(r"height='[^']+'", "height='100%'", svg, count=1)
    return svg


class DualTrackPredictor:
    """Singleton inference service loading Track A (hCaSR) + Track B (Sensory PU) + curated registry."""

    def __init__(self) -> None:
        self.track_a = self._load_or_refit(MODELS_DIR / "casr_model.joblib", "a")
        self.track_a_pec50 = self._load_optional_pec50()
        self.track_b = self._load_or_refit(MODELS_DIR / "sensory_pu_model.joblib", "b")
        self._gamma_idx = PHYSCHEM_NAMES.index("gamma_glu_motif")
        self._clen_idx = POS_FEATURE_NAMES.index("pos_chain_len")

        # Reference fingerprints for Tanimoto Applicability Domain
        _, _, _, self.casr_train_fps = extract_all_features(self.track_a["train_smiles"])
        self.casr_train_smiles_set = {canonical_smiles(s) for s in self.track_a["train_smiles"]}

        x_p_b, _, _, self.sensory_pos_fps = extract_all_features(self.track_b["pos_smiles"])
        self.sensory_pos_smiles_set = {canonical_smiles(s) for s in self.track_b["pos_smiles"]}
        # Separate stratum-matched positive fingerprints so α-peptides are NOT compared against γ-isomers (and vice versa)
        pos_is_g = x_p_b[:, self._gamma_idx] > 0.5
        self.sensory_pos_fps_gamma = [fp for fp, flag in zip(self.sensory_pos_fps, pos_is_g) if flag]
        self.sensory_pos_fps_alpha = [fp for fp, flag in zip(self.sensory_pos_fps, pos_is_g) if not flag]

        # Matched-branch reference distributions (deconfounded length-matched or legacy) for percentile calibration
        self.u_ref_gamma_lens: np.ndarray | None = None
        self.u_ref_alpha_lens: np.ndarray | None = None
        if "gamma_estimators" in self.track_b:
            self.u_ref_gamma = np.asarray(self.track_b["u_ref_gamma"], dtype=np.float64)
            self.u_ref_alpha = np.asarray(self.track_b["u_ref_alpha"], dtype=np.float64)
            if "u_ref_gamma_lens" in self.track_b:
                self.u_ref_gamma_lens = np.asarray(self.track_b["u_ref_gamma_lens"], dtype=np.int32)
                self.u_ref_gamma_within = self.u_ref_gamma
            elif "u_ref_gamma_within" in self.track_b:
                self.u_ref_gamma_within = np.asarray(self.track_b["u_ref_gamma_within"], dtype=np.float64)
            else:
                # Backward-compatible derivation for older serialized joblib
                self.u_ref_gamma_within = self.u_ref_gamma[self.u_ref_gamma >= 0.40]
                if len(self.u_ref_gamma_within) == 0:
                    self.u_ref_gamma_within = self.u_ref_gamma
            if "u_ref_alpha_lens" in self.track_b:
                self.u_ref_alpha_lens = np.asarray(self.track_b["u_ref_alpha_lens"], dtype=np.int32)
            self.u_ref = self.u_ref_gamma
        else:
            self.u_ref = self._load_background_pu_distribution()
            self.u_ref_gamma = self.u_ref
            self.u_ref_gamma_within = self.u_ref
            self.u_ref_alpha = self.u_ref

        # Curated evidence exact-match registry keyed by canonical isomeric SMILES
        self.evidence_by_smiles = self._load_evidence_registry()

        # Load methods & CV evaluation summaries for the Methods page
        self.methods_summary = self._load_methods_summary()

    def _load_optional_pec50(self) -> dict[str, Any] | None:
        path = MODELS_DIR / "casr_pec50_model.joblib"
        if not path.exists() and not (DATA_DIR / "casr_ec50.csv").exists():
            return None
        try:
            return self._load_or_refit(path, "a_pec50")
        except Exception:
            return None

    def _load_or_refit(self, path: Path, which: str) -> dict[str, Any]:
        needs_refit = not path.exists()
        obj = None
        if not needs_refit:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    obj = joblib.load(path)
                # Rebuild cleanly if scikit-learn emitted an InconsistentVersionWarning
                if any("InconsistentVersionWarning" in str(w.category) for w in caught):
                    needs_refit = True
            except Exception:
                needs_refit = True

        if needs_refit:
            from models.refit_models import refit_track_a, refit_track_a_pec50, refit_track_b

            if which == "a":
                refit_track_a()
            elif which == "a_pec50":
                if refit_track_a_pec50() is None:
                    return None
            else:
                refit_track_b()
            obj = joblib.load(path)
        return obj

    def _load_background_pu_distribution(self) -> np.ndarray:
        cand_path = DATA_DIR / "dual_track_candidates.csv"
        if cand_path.exists():
            vals = []
            with cand_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r.get("pu_role") == "U_unlabeled":
                        vals.append(float(r["track_b_sensory_pu_score"]))
            if vals:
                return np.asarray(vals, dtype=np.float64)

        # Fallback: compute from sensory_pu_corpus.csv
        with (DATA_DIR / "sensory_pu_corpus.csv").open("r", encoding="utf-8-sig", newline="") as f:
            u_smiles = [r["isomeric_smiles"] for r in csv.DictReader(f) if int(r["pu_y"]) == 0]
        x_phys, x_pos, x_fp, _ = extract_all_features(u_smiles)
        X_b = self._select_features(self.track_b["model_name"], x_phys, x_pos, x_fp)
        return self._predict_track_b_legacy(X_b)

    def _load_evidence_registry(self) -> dict[str, dict[str, Any]]:
        reg: dict[str, dict[str, Any]] = {}

        # 1. Sensory PU corpus (curated entities: 61 pos + 6 cond neg + 940 unlabeled)
        with (DATA_DIR / "sensory_pu_corpus.csv").open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                smi = canonical_smiles(r["isomeric_smiles"])
                reg[smi] = {
                    "sample_id": r["sample_id"],
                    "residues": r["residues"],
                    "pu_role": r["pu_role"],
                    "orthogonal_tag": r["orthogonal_tag"],
                    "has_casr_conflict": int(r.get("has_casr_conflict", 0) or 0),
                    "sensory_study_doi": r.get("sensory_study_doi", ""),
                    "dois": _clean_dois(
                        "|".join(filter(None, [r.get("sensory_study_doi", ""), r.get("source_dois", "")]))
                    ),
                    "evidence_states": r.get("evidence_states", ""),
                    "casr_y": None,
                    "casr_locators": "",
                    "conflict_resolution": "",
                }

        # 2. Enrich with clean Track A experimental hCaSR assay outcomes
        with (DATA_DIR / "casr_clean.csv").open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                smi = canonical_smiles(r["isomeric_smiles"])
                rec = reg.setdefault(
                    smi,
                    {
                        "sample_id": r["sample_id"],
                        "residues": r["residues"],
                        "pu_role": "U_unlabeled",
                        "orthogonal_tag": "casr_active_untested_sensory" if int(r["casr_y"]) == 1 else "casr_inactive",
                        "has_casr_conflict": 0,
                        "sensory_study_doi": "",
                        "dois": [],
                        "evidence_states": "",
                        "casr_y": None,
                        "casr_locators": "",
                        "conflict_resolution": "",
                    },
                )
                rec["casr_y"] = int(r["casr_y"])
                rec["casr_locators"] = r.get("locators", "")
                for d in _clean_dois(r.get("all_dois", "") or r.get("primary_doi", "")):
                    if d not in rec["dois"]:
                        rec["dois"].append(d)

        # 3. Attach conflict notes by sample_id
        conflict_by_id: dict[str, str] = {}
        conf_path = DATA_DIR / "conflict_audit.csv"
        if conf_path.exists():
            with conf_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    conflict_by_id[r["sample_id"]] = r.get("resolution", "")
        for rec in reg.values():
            if rec["sample_id"] in conflict_by_id:
                rec["conflict_resolution"] = conflict_by_id[rec["sample_id"]]

        return reg

    def _load_methods_summary(self) -> dict[str, Any]:
        casr_eval = {}
        pec50_eval = {}
        pu_eval = {}
        if (DATA_DIR / "casr_evaluation.json").exists():
            casr_eval = json.loads((DATA_DIR / "casr_evaluation.json").read_text(encoding="utf-8"))
        if (DATA_DIR / "casr_pec50_evaluation.json").exists():
            pec50_eval = json.loads((DATA_DIR / "casr_pec50_evaluation.json").read_text(encoding="utf-8"))
        if (DATA_DIR / "sensory_pu_evaluation.json").exists():
            pu_eval = json.loads((DATA_DIR / "sensory_pu_evaluation.json").read_text(encoding="utf-8"))

        win_a = casr_eval.get("winner", {})
        win_q = pec50_eval.get("winner", {})
        ext_a = casr_eval.get("external_lab_yamamoto_2020", {})
        win_b_name = pu_eval.get("winner_model", self.track_b["model_name"])
        tiers = pu_eval.get("candidate_tier_counts", {})

        if "combined_deconfounded_loso" in pu_eval:
            comb_b = pu_eval["combined_deconfounded_loso"]
            branches_b = pu_eval.get("winner_branches", {})
            g_id = branches_b.get("B_gamma", {}).get("id", self.track_b.get("gamma_model_id", "G3_MatchedGamma_PosSC_RF"))
            a_id = branches_b.get("B_alpha", {}).get("id", self.track_b.get("alpha_model_id", "A3_LenMatched_Intensive28_RF"))
            g_bench = pu_eval.get("gamma_stratum_benchmark", {}).get(g_id, {})
            a_bench = pu_eval.get("alpha_stratum_benchmark", {}).get(a_id, {})
            g_ortho = g_bench.get("within_gamma_orthogonal", {})
            a_ortho = a_bench.get("within_alpha_orthogonal", {})
            a_tn = a_bench.get("true_sensory_neg_audit", {})
            study_union = set(g_bench.get("per_study_lm", {}).keys()) | set(a_bench.get("per_study_lm", {}).keys())
            track_b_summary = {
                "model": win_b_name,
                "gamma_branch_id": g_id,
                "alpha_branch_id": a_id,
                "gamma_feature_set": self.track_b.get("gamma_feature_set", "pos_sidechain_32"),
                "alpha_feature_set": self.track_b.get("alpha_feature_set", "intensive_28"),
                "n_pos": self.track_b["n_pos"],
                "n_pos_gamma": self.track_b.get("n_pos_gamma", 49),
                "n_pos_alpha": self.track_b.get("n_pos_alpha", 41),
                "n_unlabeled": self.track_b.get("n_unlabeled", self.track_b.get("n_unlabeled_alpha", 844)),
                "n_gamma_decoys": self.track_b.get("n_gamma_decoys", len(self.u_ref_gamma)),
                "n_unlabeled_alpha": self.track_b.get("n_unlabeled_alpha", len(self.u_ref_alpha)),
                "n_studies": len(study_union) or 19,
                "overall_auroc": round(float(comb_b.get("overall_length_matched", {}).get("pu_auroc", 0.0)), 3),
                "gamma_auroc": round(float(comb_b.get("gamma_all_lm", {}).get("pu_auroc", 0.0)), 3),
                "gamma_l3plus_auroc": round(float(comb_b.get("gamma_L3plus_lm", {}).get("pu_auroc", 0.0)), 3),
                "non_gamma_auroc": round(float(comb_b.get("alpha_all_lm", {}).get("pu_auroc", 0.0)), 3),
                "alpha_l4plus_auroc": round(float(comb_b.get("alpha_L4plus_lm", {}).get("pu_auroc", 0.0)), 3),
                "alpha_length_rho": round(float(a_bench.get("length_spearman_rho_2to9", 0.0)), 3),
                "gamma_length_rho": round(float(g_bench.get("length_spearman_rho", 0.0)), 3),
                "alpha_true_sensory_auroc": round(float(a_tn.get("length_matched_auroc", 0.0)), 3),
                "recall_top10pct": round(float(comb_b.get("overall_length_matched", {}).get("recall_top10pct", 0.0)), 3),
                "ef_top10pct": round(float(comb_b.get("overall_length_matched", {}).get("ef_top10pct", 0.0)), 2),
                "gamma_casr_active_l3_pct": round(float(g_ortho.get("casr_pos_L3plus_med_pct", 0.0)) * 100, 1),
                "gamma_casr_active_vs_decoy_auc": round(float(g_ortho.get("casr_pos_vs_ref_auc", 0.0)), 3),
                "orthogonal_casr_active_pct": round(float(g_ortho.get("casr_pos_L3plus_med_pct", 0.0)) * 100, 1),
                "orthogonal_other_taste_pct": round(
                    float(a_ortho.get("surrogate_other_taste_or_antiox", {}).get("median_lm_pct", 0.0)) * 100, 1
                ),
            }
        else:
            win_b = pu_eval.get("loso_cv", {}).get(win_b_name, {})
            true_b = pu_eval.get("true_sensory_zero_pseudoneg_benchmark", {})
            ortho = pu_eval.get("orthogonal_validation", {}).get("groups", {})
            track_b_summary = {
                "model": win_b_name,
                "n_pos": self.track_b["n_pos"],
                "n_unlabeled": self.track_b.get("n_unlabeled", 935),
                "n_studies": len(win_b.get("per_study", {})) or 19,
                "overall_auroc": round(float(win_b.get("overall", {}).get("pu_auroc", 0.0)), 3),
                "gamma_auroc": round(float(win_b.get("gamma_only", {}).get("pu_auroc", 0.0)), 3),
                "non_gamma_auroc": round(float(win_b.get("non_gamma_only", {}).get("pu_auroc", 0.0)), 3),
                "alpha_true_sensory_auroc": round(float(true_b.get("alpha_pos_vs_alpha_cond_neg_auroc", 0.0)), 3),
                "recall_top10pct": round(float(win_b.get("overall", {}).get("recall_top10pct", 0.0)), 3),
                "ef_top10pct": round(float(win_b.get("overall", {}).get("ef_top10pct", 0.0)), 2),
                "orthogonal_casr_active_pct": round(
                    float(ortho.get("casr_active_untested_sensory", {}).get("median_pct_vs_bg", 0.0)) * 100, 1
                ),
                "orthogonal_other_taste_pct": round(
                    float(
                        (ortho.get("surrogate_other_taste_or_antiox") or ortho.get("other_taste_or_bioactive_control") or {})
                        .get("median_pct_vs_bg", 0.0)
                    ) * 100, 1
                ),
            }

        return {
            "track_a": {
                "model": self.track_a["model_name"],
                "feature_set": self.track_a["feature_set"],
                "n_train": self.track_a["n_train"],
                "n_active": self.track_a["n_active"],
                "n_inactive": self.track_a["n_inactive"],
                "ap": round(float(win_a.get("ap", 0.0)), 3),
                "ap_ci95": [round(float(x), 3) for x in win_a.get("ap_ci95", [0.0, 0.0])],
                "auroc": round(float(win_a.get("auroc", 0.0)), 3),
                "auroc_ci95": [round(float(x), 3) for x in win_a.get("auroc_ci95", [0.0, 0.0])],
                "brier": round(float(win_a.get("brier", 0.0)), 3),
                "mcc": round(float(win_a.get("mcc", 0.0)), 3),
                "calibrated_threshold": round(float(win_a.get("calibrated_threshold_mean", self.track_a.get("calibrated_threshold", 0.61))), 3),
                "external_lab_n": ext_a.get("n", 8),
                "external_lab_ap": round(float(ext_a.get("ap", 0.962)), 3),
                "external_lab_auroc": round(float(ext_a.get("auroc", 0.714)), 3),
                "pec50_n_train": pec50_eval.get("n_train_hek293", 36),
                "pec50_spearman": round(float(win_q.get("spearman_rho", 0.0)), 3),
                "pec50_r2": round(float(win_q.get("r2", 0.0)), 3),
                "pec50_mae": round(float(win_q.get("mae", 0.0)), 3),
                "top_physchem_drivers": [
                    {"feature": d["feature"], "mean_ap_drop": round(float(d["mean_ap_drop"]), 4)}
                    for d in casr_eval.get("physchem_permutation_importance", [])[:6]
                ],
            },
            "track_b": track_b_summary,
            "thresholds": {
                "casr_prob_high": CASR_PROB_THRESHOLD,
                "casr_borderline_prob_high": CASR_BORDERLINE_PROB_THRESHOLD,
                "casr_ad_tanimoto_green": CASR_AD_TANIMOTO_IN_DOMAIN,
                "casr_ad_tanimoto_amber": CASR_AD_TANIMOTO_BORDERLINE,
                "casr_ad_max_residues": CASR_AD_MAX_RESIDUES,
                "sensory_pu_top_pct": SENSORY_PU_TOP_PCT,
            },
            "candidate_tier_counts": tiers,
        }

    @staticmethod
    def _select_features(
        name: str,
        x_phys: np.ndarray,
        x_pos: np.ndarray,
        x_fp: np.ndarray,
        residues_list: list[str] | None = None,
    ) -> np.ndarray:
        low = name.lower()
        if "pos_sidechain" in low:
            return sidechain_pos_from_array(x_pos)
        if "intensive" in low:
            res_in = residues_list if residues_list is not None else [""] * len(x_phys)
            return intensive_features_from_arrays(x_phys, x_pos, res_in)
        if "combined_571" in low:
            return np.hstack([x_phys, x_pos, x_fp])
        if "phys_pos" in low:
            return np.hstack([x_phys, x_pos])
        if "physchem" in low:
            return x_phys
        if "morgan" in low:
            return x_fp
        return np.hstack([x_phys, x_fp])

    @staticmethod
    def _length_matched_pct(
        score: float,
        query_len: int,
        ref_scores: np.ndarray,
        ref_lens: np.ndarray | None,
    ) -> tuple[float, int]:
        """Rank a query strictly against reference peptides of identical length (+-1/+-2 fallback if sparse)."""
        if ref_lens is None or len(ref_lens) != len(ref_scores):
            pct = float(np.mean(ref_scores < score) + 0.5 * np.mean(ref_scores == score))
            return pct, int(len(ref_scores))
        mask = ref_lens == int(query_len)
        if mask.sum() < 5:
            mask = np.abs(ref_lens - int(query_len)) <= 1
        if mask.sum() < 5:
            mask = np.abs(ref_lens - int(query_len)) <= 2
        ref = ref_scores[mask] if mask.sum() >= 3 else ref_scores
        pct = float(np.mean(ref < score) + 0.5 * np.mean(ref == score))
        return pct, int(len(ref))

    def _predict_track_b_legacy(self, X_b: np.ndarray) -> np.ndarray:
        return np.mean([est.predict_proba(X_b)[:, 1] for est in self.track_b["estimators"]], axis=0)

    def _predict_track_b_batch(
        self,
        x_phys: np.ndarray,
        x_pos: np.ndarray,
        x_fp: np.ndarray,
        residues_list: list[str] | None = None,
        query_lens: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], list[int]]:
        if "gamma_estimators" in self.track_b:
            g_fset = self.track_b.get("gamma_feature_set", "phys_pos_59")
            a_fset = self.track_b.get("alpha_feature_set", "physchem_23")
            x_g = self._select_features(g_fset, x_phys, x_pos, x_fp, residues_list=residues_list)
            x_a = self._select_features(a_fset, x_phys, x_pos, x_fp, residues_list=residues_list)
            sc_g = np.mean([est.predict_proba(x_g)[:, 1] for est in self.track_b["gamma_estimators"]], axis=0)
            sc_a = np.mean([est.predict_proba(x_a)[:, 1] for est in self.track_b["alpha_estimators"]], axis=0)
            is_g = x_phys[:, self._gamma_idx] > 0.5
            raw = np.where(is_g, sc_g, sc_a)
            pcts = np.zeros(len(raw), dtype=np.float64)
            within_pcts = np.zeros(len(raw), dtype=np.float64)
            branches: list[str] = []
            strata: list[str] = []
            lm_bg_counts: list[int] = []

            is_deconf = (self.u_ref_gamma_lens is not None) or (self.u_ref_alpha_lens is not None)
            g_branch_label = "B_gamma_posSC32_matched" if "pos_sidechain" in g_fset.lower() else f"B_gamma_{g_fset}"
            a_branch_label = "B_alpha_intensive28_lenmatched" if "intensive" in a_fset.lower() else f"B_alpha_{a_fset}"

            for i in range(len(raw)):
                s = float(raw[i])
                q_len = (
                    int(query_lens[i])
                    if (query_lens is not None and query_lens[i] is not None)
                    else max(1, int(round(float(x_pos[i, self._clen_idx]))))
                )
                if is_g[i]:
                    ref = self.u_ref_gamma
                    ref_w = self.u_ref_gamma_within
                    ref_l = self.u_ref_gamma_lens
                    branches.append(g_branch_label)
                    strata.append("gamma")
                else:
                    ref = self.u_ref_alpha
                    ref_w = self.u_ref_alpha
                    ref_l = self.u_ref_alpha_lens
                    branches.append(a_branch_label)
                    strata.append("alpha")
                if is_deconf:
                    p_lm, n_lm = self._length_matched_pct(s, q_len, ref, ref_l)
                    pcts[i] = p_lm
                    within_pcts[i] = float(np.mean(ref_w < s) + 0.5 * np.mean(ref_w == s))
                    lm_bg_counts.append(n_lm)
                else:
                    pcts[i] = float(np.mean(ref < s) + 0.5 * np.mean(ref == s))
                    within_pcts[i] = float(np.mean(ref_w < s) + 0.5 * np.mean(ref_w == s))
                    lm_bg_counts.append(int(len(ref_w)))
            return raw, pcts, within_pcts, branches, strata, lm_bg_counts

        X_b = self._select_features(self.track_b["model_name"], x_phys, x_pos, x_fp, residues_list=residues_list)
        raw = self._predict_track_b_legacy(X_b)
        pcts = np.array(
            [float(np.mean(self.u_ref < s) + 0.5 * np.mean(self.u_ref == s)) for s in raw],
            dtype=np.float64,
        )
        is_g = x_phys[:, self._gamma_idx] > 0.5
        strata = ["gamma" if g else "alpha" for g in is_g]
        return raw, pcts, pcts.copy(), [self.track_b["model_name"]] * len(raw), strata, [int(len(self.u_ref))] * len(raw)

    def _classify_evidence_badge(self, ev: dict[str, Any] | None) -> dict[str, Any]:
        if ev is None:
            return {
                "matched": False,
                "code": "novel_unseen",
                "sample_id": None,
                "dois": [],
                "casr_y": None,
                "has_conflict": False,
                "conflict_resolution": "",
            }
        pu_role = ev["pu_role"]
        tag = ev["orthogonal_tag"]
        has_conf = bool(ev["has_casr_conflict"])
        casr_y = ev["casr_y"]

        if pu_role == "P_sensory_confirmed":
            code = "confirmed_sensory_positive"
        elif pu_role == "N_sensory_conditional_holdout":
            code = "conditional_sensory_negative"
        elif has_conf and "inter_assay" in (ev.get("conflict_resolution") or ""):
            code = "inter_assay_casr_conflict"
        elif has_conf or tag == "casr_inactive" or casr_y == 0:
            code = "casr_inactive_tested"
        elif casr_y == 1 or tag == "casr_active_untested_sensory":
            code = "casr_active_tested"
        elif tag == "abstract_or_patent_sensory_unverified":
            code = "abstract_or_patent_unverified"
        else:
            code = "unlabeled_library_member"

        return {
            "matched": True,
            "code": code,
            "sample_id": ev["sample_id"],
            "dois": ev["dois"][:4],
            "casr_y": casr_y,
            "has_conflict": has_conf,
            "conflict_resolution": ev.get("conflict_resolution", ""),
        }

    def predict_parsed_batch(
        self,
        items: list[tuple[ParsedStructure, Chem.Mol]],
        include_svg: bool = True,
    ) -> list[dict[str, Any]]:
        if not items:
            return []

        mols = [m for _, m in items]
        x_phys, x_pos, x_fp, fps = extract_all_features_from_mols(mols)

        X_a = self._select_features(self.track_a["feature_set"], x_phys, x_pos, x_fp)
        casr_probs = self.track_a["model"].predict_proba(X_a)[:, 1]

        pec50_preds = None
        if self.track_a_pec50 is not None:
            X_q = self._select_features(self.track_a_pec50["feature_set"], x_phys, x_pos, x_fp)
            pec50_preds = self.track_a_pec50["model"].predict(X_q)

        residues_list: list[str] = []
        query_lens: list[int] = []
        for idx, (parsed, _) in enumerate(items):
            if parsed.residues is not None:
                residues_list.append(parsed.residues)
            else:
                ev_hit = self.evidence_by_smiles.get(parsed.isomeric_smiles)
                residues_list.append((ev_hit.get("residues") or "") if ev_hit else "")
            q_len = (
                int(parsed.residue_len)
                if parsed.residue_len is not None
                else max(1, int(round(float(x_pos[idx, self._clen_idx]))))
            )
            query_lens.append(q_len)

        pu_scores, pu_pcts, pu_within_pcts, pu_branches, pu_strata, pu_lm_bg_ns = self._predict_track_b_batch(
            x_phys, x_pos, x_fp, residues_list=residues_list, query_lens=query_lens
        )
        ad_a_arr = max_tanimoto(fps, self.casr_train_fps)
        ad_b_all_arr = max_tanimoto(fps, self.sensory_pos_fps)
        ad_b_gamma_arr = max_tanimoto(fps, self.sensory_pos_fps_gamma)
        ad_b_alpha_arr = max_tanimoto(fps, self.sensory_pos_fps_alpha)

        results: list[dict[str, Any]] = []
        for idx, (parsed, mol) in enumerate(items):
            smi = parsed.isomeric_smiles
            c_prob = float(casr_probs[idx])
            pu_raw = float(pu_scores[idx])
            pu_pct = float(pu_pcts[idx])
            pu_within_pct = float(pu_within_pcts[idx])
            pu_branch = pu_branches[idx]
            pu_stratum = pu_strata[idx]
            ad_a = float(ad_a_arr[idx])
            # Stratum-matched sensory similarity (prevents α-peptides from inflating similarity via γ-isomers)
            ad_b = float(ad_b_gamma_arr[idx] if pu_stratum == "gamma" else ad_b_alpha_arr[idx])
            ad_b_all = float(ad_b_all_arr[idx])

            in_casr_train = smi in self.casr_train_smiles_set
            len_ok = (
                parsed.residue_len <= CASR_AD_MAX_RESIDUES
                if parsed.residue_len is not None
                else parsed.mol_wt <= CASR_AD_MAX_MW_SMILES
            )
            in_casr_domain = (ad_a >= CASR_AD_TANIMOTO_IN_DOMAIN) and len_ok
            in_casr_borderline = (CASR_AD_TANIMOTO_BORDERLINE <= ad_a < CASR_AD_TANIMOTO_IN_DOMAIN) and len_ok

            if in_casr_train:
                ad_light = "green"
                ad_code = "in_casr_training_data"
            elif in_casr_domain:
                ad_light = "green"
                ad_code = "in_domain"
            elif in_casr_borderline:
                ad_light = "amber"
                ad_code = "borderline_similarity"
            elif not len_ok:
                ad_light = "red"
                ad_code = "out_of_domain_length"
            else:
                ad_light = "red"
                ad_code = "out_of_domain_similarity"

            ev_raw = self.evidence_by_smiles.get(smi)
            evidence = self._classify_evidence_badge(ev_raw)

            # Priority tier logic strictly aligned with dual_track/run_track_b_sensory_pu.py
            if evidence["code"] == "confirmed_sensory_positive":
                tier = "Confirmed_Sensory_Positive"
            elif evidence["code"] == "conditional_sensory_negative":
                tier = "Confirmed_Sensory_Cond_Negative"
            elif evidence["code"] in ("casr_inactive_tested", "inter_assay_casr_conflict"):
                tier = "Hold_CaSR_Inactive_or_Conflict"
            elif pu_pct >= SENSORY_PU_TOP_PCT and c_prob >= CASR_PROB_THRESHOLD and in_casr_domain:
                tier = "Tier1_DualTrack_HighPriority"
            elif pu_pct >= SENSORY_PU_TOP_PCT:
                tier = "Tier2_SensoryPU_High_CheckCaSR"
            elif c_prob >= CASR_PROB_THRESHOLD and in_casr_domain:
                tier = "Tier2_CaSR_High_MechanismLead"
            elif c_prob >= CASR_BORDERLINE_PROB_THRESHOLD and in_casr_borderline:
                tier = "Tier2_BorderlineAD_CaSR_Lead"
            else:
                tier = "Tier3_LowerPriority"

            # Extract concise key physchem properties for metadata footer
            phys_map = {
                name: round(float(x_phys[idx, j]), 3)
                for j, name in enumerate(PHYSCHEM_NAMES)
                if name in ("tpsa", "clogp", "hbd", "hba", "chiral_centers", "gamma_glu_motif", "amide_bonds")
            }

            in_domain_eff = in_casr_domain or in_casr_train
            pred_pec50 = round(float(pec50_preds[idx]), 2) if (pec50_preds is not None and in_domain_eff) else None
            pred_ec50_uM = round(float(10.0 ** (6.0 - float(pec50_preds[idx]))), 2) if pred_pec50 is not None else None

            results.append({
                "structure": parsed.to_dict(),
                "svg": render_mol_svg(mol) if include_svg else None,
                "track_a": {
                    "casr_prob": round(c_prob, 4),
                    "pred_pec50": pred_pec50,
                    "pred_ec50_uM": pred_ec50_uM,
                    "threshold": CASR_PROB_THRESHOLD,
                    "calibrated_threshold": float(self.track_a.get("calibrated_threshold", 0.61)),
                    "above_threshold": c_prob >= CASR_PROB_THRESHOLD,
                    "ad_tanimoto": round(ad_a, 4),
                    "ad_light": ad_light,
                    "ad_code": ad_code,
                    "in_domain": in_domain_eff,
                },
                "track_b": {
                    "stratum": pu_stratum,
                    "branch": pu_branch,
                    "stratum_pos_n": len(self.sensory_pos_fps_gamma) if pu_stratum == "gamma" else len(self.sensory_pos_fps_alpha),
                    "stratum_bg_n": len(self.u_ref_gamma_within) if pu_stratum == "gamma" else len(self.u_ref_alpha),
                    "length_matched_bg_n": pu_lm_bg_ns[idx],
                    "query_len_used": query_lens[idx],
                    "sensory_pu_score": round(pu_raw, 4),
                    "sensory_pct": round(pu_pct, 4),
                    "top_percent": round((1.0 - pu_pct) * 100.0, 1),
                    "within_stratum_pct": round(pu_within_pct, 4),
                    "within_stratum_top_percent": round((1.0 - pu_within_pct) * 100.0, 1),
                    "threshold_pct": SENSORY_PU_TOP_PCT,
                    "above_threshold": pu_pct >= SENSORY_PU_TOP_PCT,
                    "ad_tanimoto": round(ad_b, 4),
                    "ad_tanimoto_all": round(ad_b_all, 4),
                },
                "tier": tier,
                "evidence": evidence,
                "physchem_brief": phys_map,
            })

        return results

    def predict_single(
        self,
        *,
        mode: str = "sequence",
        sequence: str = "",
        gamma_sites=None,
        d_sites=None,
        smiles: str = "",
        label: str | None = None,
        include_svg: bool = True,
    ) -> dict[str, Any]:
        if mode == "smiles":
            parsed, mol = parse_smiles_input(smiles, label=label)
        else:
            parsed, mol = parse_peptide(sequence, gamma_sites=gamma_sites, d_sites=d_sites)
        return self.predict_parsed_batch([(parsed, mol)], include_svg=include_svg)[0]


_PREDICTOR: DualTrackPredictor | None = None


def get_predictor() -> DualTrackPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = DualTrackPredictor()
    return _PREDICTOR
