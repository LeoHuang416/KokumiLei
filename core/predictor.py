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
    SMARTS,
    canonical_smiles,
    extract_features,
    extract_features_from_mols,
    max_tanimoto,
)
from core.peptide_parser import ParsedStructure, parse_peptide, parse_smiles_input

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"

# Track A & B decision thresholds (matching dual_track/run_track_b_sensory_pu.py)
CASR_PROB_THRESHOLD = 0.65
CASR_BORDERLINE_PROB_THRESHOLD = 0.78  # Stricter prob cutoff (above RBF-SVM far-field asymptote ~0.74) for amber AD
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
        self.track_b = self._load_or_refit(MODELS_DIR / "sensory_pu_model.joblib", "b")

        # Reference fingerprints for Tanimoto Applicability Domain
        _, _, self.casr_train_fps = extract_features(self.track_a["train_smiles"])
        self.casr_train_smiles_set = {canonical_smiles(s) for s in self.track_a["train_smiles"]}

        _, _, self.sensory_pos_fps = extract_features(self.track_b["pos_smiles"])
        self.sensory_pos_smiles_set = {canonical_smiles(s) for s in self.track_b["pos_smiles"]}

        # Exact unlabeled background OOB reference distribution (n=940) for percentile calibration
        self.u_ref = self._load_background_pu_distribution()

        # Curated evidence exact-match registry keyed by canonical isomeric SMILES
        self.evidence_by_smiles = self._load_evidence_registry()

        # Load methods & CV evaluation summaries for the Methods page
        self.methods_summary = self._load_methods_summary()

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
            from models.refit_models import refit_track_a, refit_track_b

            if which == "a":
                refit_track_a()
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
        x_phys, x_fp, _ = extract_features(u_smiles)
        X_b = self._select_features(self.track_b["model_name"], x_phys, x_fp)
        return self._predict_track_b_raw(X_b)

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
        pu_eval = {}
        if (DATA_DIR / "casr_evaluation.json").exists():
            casr_eval = json.loads((DATA_DIR / "casr_evaluation.json").read_text(encoding="utf-8"))
        if (DATA_DIR / "sensory_pu_evaluation.json").exists():
            pu_eval = json.loads((DATA_DIR / "sensory_pu_evaluation.json").read_text(encoding="utf-8"))

        win_a = casr_eval.get("winner", {})
        ext_a = casr_eval.get("external_lab_yamamoto_2020", {})
        win_b_name = pu_eval.get("winner_model", self.track_b["model_name"])
        win_b = pu_eval.get("loso_cv", {}).get(win_b_name, {})
        ortho = pu_eval.get("orthogonal_validation", {}).get("groups", {})
        tiers = pu_eval.get("candidate_tier_counts", {})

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
                "external_lab_n": ext_a.get("n", 8),
                "external_lab_auroc": round(float(ext_a.get("auroc", 1.0)), 3),
                "top_physchem_drivers": [
                    {"feature": d["feature"], "mean_ap_drop": round(float(d["mean_ap_drop"]), 4)}
                    for d in casr_eval.get("physchem_permutation_importance", [])[:6]
                ],
            },
            "track_b": {
                "model": win_b_name,
                "n_pos": self.track_b["n_pos"],
                "n_unlabeled": self.track_b["n_unlabeled"],
                "n_studies": len(win_b.get("per_study", {})) or 13,
                "overall_auroc": round(float(win_b.get("overall", {}).get("pu_auroc", 0.0)), 3),
                "gamma_auroc": round(float(win_b.get("gamma_only", {}).get("pu_auroc", 0.0)), 3),
                "non_gamma_auroc": round(float(win_b.get("non_gamma_only", {}).get("pu_auroc", 0.0)), 3),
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
            },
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
    def _select_features(name: str, x_phys: np.ndarray, x_fp: np.ndarray) -> np.ndarray:
        low = name.lower()
        if "physchem" in low:
            return x_phys
        if "morgan" in low:
            return x_fp
        return np.hstack([x_phys, x_fp])

    def _predict_track_b_raw(self, X_b: np.ndarray) -> np.ndarray:
        return np.mean([est.predict_proba(X_b)[:, 1] for est in self.track_b["estimators"]], axis=0)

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
        x_phys, x_fp, fps = extract_features_from_mols(mols)

        X_a = self._select_features(self.track_a["feature_set"], x_phys, x_fp)
        X_b = self._select_features(self.track_b["model_name"], x_phys, x_fp)

        casr_probs = self.track_a["model"].predict_proba(X_a)[:, 1]
        pu_scores = self._predict_track_b_raw(X_b)
        ad_a_arr = max_tanimoto(fps, self.casr_train_fps)
        ad_b_arr = max_tanimoto(fps, self.sensory_pos_fps)

        results: list[dict[str, Any]] = []
        for idx, (parsed, mol) in enumerate(items):
            smi = parsed.isomeric_smiles
            c_prob = float(casr_probs[idx])
            pu_raw = float(pu_scores[idx])
            pu_pct = float(
                np.mean(self.u_ref < pu_raw) + 0.5 * np.mean(self.u_ref == pu_raw)
            )
            ad_a = float(ad_a_arr[idx])
            ad_b = float(ad_b_arr[idx])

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

            results.append({
                "structure": parsed.to_dict(),
                "svg": render_mol_svg(mol) if include_svg else None,
                "track_a": {
                    "casr_prob": round(c_prob, 4),
                    "threshold": CASR_PROB_THRESHOLD,
                    "above_threshold": c_prob >= CASR_PROB_THRESHOLD,
                    "ad_tanimoto": round(ad_a, 4),
                    "ad_light": ad_light,
                    "ad_code": ad_code,
                    "in_domain": in_casr_domain or in_casr_train,
                },
                "track_b": {
                    "sensory_pu_score": round(pu_raw, 4),
                    "sensory_pct": round(pu_pct, 4),
                    "top_percent": round((1.0 - pu_pct) * 100.0, 1),
                    "threshold_pct": SENSORY_PU_TOP_PCT,
                    "above_threshold": pu_pct >= SENSORY_PU_TOP_PCT,
                    "ad_tanimoto": round(ad_b, 4),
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
