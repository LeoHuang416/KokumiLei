"""P1 / P1.5 3D Docking & Physical Filter Engine for KokumiLei.

Designed for dual-mode deployment:
  - Always available everywhere (CPU / Docker / Hugging Face Spaces / Local):
      1. Precomputed benchmark explorer: 114-peptide P1 docking library + 28-peptide P1.5 cliff MD/MM-GBSA library.
      2. Stage A Fast Physical Filter (pure RDKit, ~4-12 s/peptide): pH 7.4 zwitterion protonation,
         stereochemistry-preserving ETKDGv3 + MMFF94s conformer ensemble, dual-receptor (5K5S + 7M3G)
         Kabsch N-terminal anchoring onto crystal L-Trp, C-beta exit vector alignment (anc_cb_cos),
         anchored conformational strain (anc_strain_kcal), steric clash audit, and 3D complex PDB/SDF export.
  - Auto-unlocked when installed locally (zero extra Docker dependencies):
      3. Local AutoDock Vina 1.2.7 + Meeko anchored local scoring & VFT/7TM docking check.
      4. Local GPU OpenMM + OpenFF Sage 2.2.1 + NAGL + PDBFixer Stage B Explicit-Water TIP3P MD
         (10 ps induced-fit equilibration + 24 ps unrestrained production) + 4-component OBC2 MM-GBSA,
         VFT pocket distortion (md_pocket_rmsd_A), and final anchor drift (md_nt_rmsd_final).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

ROOT = Path(__file__).resolve().parent.parent
DATA_3D_DIR = ROOT / "data" / "structure_3d"
CLIFF_POSES_DIR = DATA_3D_DIR / "cliff_poses"
MD_WATER_CACHE_DIR = DATA_3D_DIR / "md_water_cache"
CURATED_WATER_CLIFFS = ("cliff_18", "cliff_01", "cliff_02", "cliff_07", "cliff_05", "cliff_10")
VFT_ANCHOR_RIDS = {145, 147, 168, 170, 218, 297}
WATER_SHELL_CUTOFF_A = 8.0
WATER_FIRST_SHELL_A = 3.5
HBOND_CUTOFF_A = 3.5
MAX_BULK_WATERS_VIS = 2600
MAX_3D_BATCH = 100

# Verified canonical VFT orthosteric anchor atoms in 5K5S (Geng et al., Nature 2016)
VFT_COOH_ANCHOR = {(145, "OG1"), (147, "N"), (147, "OG"), (168, "N"), (170, "OG"), (170, "N")}
VFT_NH3_ANCHOR = {(168, "O"), (170, "OG"), (297, "OE1"), (297, "OE2"), (170, "O"), (218, "OH")}
VFT_LB1_CA_RIDS = {145, 147, 168, 170}
VFT_LB2_CA_RIDS = {218, 297, 416}

OBC2_PARAMS = {
    1: (0.120, 0.85),
    6: (0.170, 0.72),
    7: (0.155, 0.79),
    8: (0.150, 0.85),
    15: (0.185, 0.86),
    16: (0.180, 0.96),
    9: (0.150, 0.88),
    17: (0.170, 0.80),
}

PAT_NTERM_ZWIT = Chem.MolFromSmarts("[NX4+,NX3;H3,H2][CH1,CH2]C(=O)[O-,OH]")
PAT_NTERM_ALPHA = Chem.MolFromSmarts("[NX4+,NX3;H3,H2][CH1,CH2]C(=O)[NX3]")
PAT_GAMMA_GLU = Chem.MolFromSmarts("[NX4+,NX3;H3,H2][CH1](C(=O)[O-,OH])CCC(=O)[NX3,OX2]")

# Legacy P1.5 24ps single-trajectory diagnostic thresholds (kept for reference lights;
# operational verdicts now use calibrated frozen comp2/comp3 + 30ns x 3 MD rules below)
THRESHOLDS = {
    "anc_cb_cos": {"pass": 0.95, "warn": 0.90, "higher_better": True},
    "anc_strain_kcal": {"pass": 18.0, "warn": 25.0, "higher_better": False},
    "md_pocket_rmsd_A": {"pass": 1.08, "warn": 1.15, "higher_better": False},
    "md_nt_rmsd_final": {"pass": 1.00, "warn": 1.50, "higher_better": False},
}

# ==================== CALIBRATED 3-TIER THRESHOLD CONFIGURATION (SINGLE SOURCE OF TRUTH) ====================

# Layer 2 frozen discovery (gamma-27, ddof=0) standardization parameters — zero leakage to external n=38
LAYER2_NORM_GAMMA27: dict[str, dict[str, float]] = {
    "anc_cb_cos": {"mu": 0.9527, "sd": 0.0555, "sign": 1.0},
    "anc_strain_kcal": {"mu": 20.5926, "sd": 15.3660, "sign": -1.0},
    "md_pocket_rmsd_A": {"mu": 1.0733, "sd": 0.1330, "sign": -1.0},
    "md_nt_rmsd_final": {"mu": 0.9380, "sd": 0.5726, "sign": -1.0},
}

LAYER2_CUTOFFS: dict[str, Any] = {
    "track_a_2d_min": 0.610,
    "comp2": {"green_min": 0.50, "red_max": -0.50},
    "comp3": {"green_min": 0.50, "red_max": -0.50, "cascade_min": 0.00},
}

# Layer 3 continuous 30 ns x 3 MD composite standardization (gamma-27, ddof=0)
COMP30_NORM_GAMMA27: dict[str, dict[str, tuple[float, float, float]]] = {
    "full": {
        "anc_cb_cos": (0.9527, 0.0555, 1.0),
        "anc_strain_kcal": (20.5926, 15.3660, -1.0),
        "md30_dG_plus_strain_mean_kcal": (-19.8011, 14.1516, -1.0),
        "md30_lobe_open_mean_dA": (0.2730, 0.2554, -1.0),
    },
    "pure": {
        "md30_dG_plus_strain_mean_kcal": (-19.8011, 14.1516, -1.0),
        "md30_dual_anchor_occ_mean": (0.9046, 0.2017, 1.0),
        "md30_nt_rmsd_mean_A": (1.0088, 0.3460, -1.0),
        "md30_lobe_open_mean_dA": (0.2730, 0.2554, -1.0),
    },
}

# Layer 3 (30 ns x 3 explicit-water MD, 10-30 ns window) three risk profiles
MD30_PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {
        "label_zh": "平衡推荐档 (Balanced)",
        "label_en": "Balanced (Recommended)",
        "dual_anchor_occ": {"green_min": 0.90, "red_max": 0.70},
        "nt_rmsd_mean_A": {"green_max": 1.35, "red_min": 1.45},
        "dG_plus_strain_kcal": {"green_max": -22.0, "red_min": -12.0},
        "lobe_open_dA": {"green_max": 0.45, "red_min": 0.50},
        "anc_strain_guard": {"amber_min": 25.0, "red_strain_min": 40.0, "red_dgs_min": -15.0},
    },
    "high_spec": {
        "label_zh": "严控假阳档 (High-Spec)",
        "label_en": "High-Specificity (FP Control)",
        "dual_anchor_occ": {"green_min": 0.95, "red_max": 0.75},
        "nt_rmsd_mean_A": {"green_max": 1.15, "red_min": 1.35},
        "dG_plus_strain_kcal": {"green_max": -24.0, "red_min": -15.0},
        "lobe_open_dA": {"green_max": 0.35, "red_min": 0.48},
        "anc_strain_guard": {"amber_min": 15.0, "red_strain_min": 25.0, "red_dgs_min": None},
    },
    "high_recall": {
        "label_zh": "保召回安全底线档 (High-Recall)",
        "label_en": "High-Recall (Conservative Veto)",
        "dual_anchor_occ": {"green_min": 0.85, "red_max": 0.65},
        "nt_rmsd_mean_A": {"green_max": 1.35, "red_min": 1.50},
        "dG_plus_strain_kcal": {"green_max": -20.0, "red_min": -10.0},
        "lobe_open_dA": {"green_max": 0.45, "red_min": 0.55},
        "anc_strain_guard": {"amber_min": 30.0, "red_strain_min": 40.0, "red_dgs_min": -15.0},
    },
}

MD30_QC_THRESHOLDS: dict[str, float] = {
    "half_drift_dG_kcal_max": 5.0,
    "half_drift_pkt_A_max": 0.25,
    "rep_sd_dG_info_max": 10.0,
}

# Active gamma-12 cohort medians (10-30 ns window) for broad-spectrum Delta_cohort reporting
MD30_ACTIVE_COHORT_BASELINE: dict[str, float] = {
    "dG_plus_strain_kcal": -24.695,
    "pocket_rmsd_A": 1.353,
    "nt_rmsd_A": 0.8275,
    "lobe_open_dA": 0.219,
    "dual_anchor_occ": 0.999,
}

# Layer 3B Matched-Pair SAR Advisory thresholds (relative to parent ref such as g-EVG / g-EV)
MD30_MATCHED_PAIR_THRESHOLDS: dict[str, float] = {
    "severe_d_dG_plus_strain_kcal": 15.0,
    "severe_d_nt_rmsd_A": 0.45,
    "severe_d_dual_occ": -0.25,
    "moderate_d_dG_plus_strain_kcal": 10.0,
    "moderate_d_pkt_rmsd_A": 0.15,
}

_CAP_CACHE: dict[str, Any] | None = None
_LIB_SINGLETON: "Structure3DLibrary | None" = None
_GPU_LOCK = threading.Lock()
_TRP_REF_CACHE: dict[str, dict[str, np.ndarray]] = {}
_POCKET_HEAVY_CACHE: dict[str, np.ndarray] = {}
_STAGE_B_REC_CACHE: dict[str, Any] | None = None
_LIVE_CACHE_LOCK = threading.Lock()
_LIVE_STAGE_A_CACHE: dict[tuple[str, int, bool], dict[str, Any]] = {}
_LIVE_STAGE_B_CACHE: dict[str, dict[str, Any]] = {}
_MAX_LIVE_STAGE_A = 320
_MAX_LIVE_STAGE_B = 48


# ==================== RUNTIME CAPABILITY DETECTION ====================

def _find_vina_binary() -> Path | None:
    env_bin = os.environ.get("KOKUMILEI_VINA_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    which_v = shutil.which("vina")
    if which_v:
        return Path(which_v)
    sibling = ROOT.parent / "dual_track" / "docking" / "bin" / ("vina.exe" if os.name == "nt" else "vina")
    if sibling.is_file():
        return sibling
    local_bin = ROOT / "bin" / ("vina.exe" if os.name == "nt" else "vina")
    if local_bin.is_file():
        return local_bin
    return None


def _probe_openmm_gpu() -> tuple[bool, str | None, dict[str, str], str]:
    """Detect whether OpenMM + OpenFF + NAGL + PDBFixer + a discrete OpenCL/CUDA GPU are available."""
    missing = []
    for mod in ("openmm", "pdbfixer", "openff.toolkit", "openff.interchange", "openff.nagl"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)
    if missing:
        return False, None, {}, f"Optional local MD stack not installed ({', '.join(missing)}); cloud-safe Stage A mode active."

    try:
        import openmm as mm

        # Prefer CUDA if compiled in OpenMM, else probe OpenCL discrete GPU
        pnames = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
        if "CUDA" in pnames:
            try:
                plat = mm.Platform.getPlatformByName("CUDA")
                sys_t = mm.System()
                sys_t.addParticle(12.0)
                ctx = mm.Context(sys_t, mm.VerletIntegrator(0.001), plat, {"Precision": "mixed"})
                dname = plat.getPropertyValue(ctx, "DeviceName")
                del ctx
                return True, f"CUDA: {dname}", {"platform": "CUDA", "Precision": "mixed"}, "GPU CUDA accelerated explicit-water MD ready."
            except Exception:
                pass

        if "OpenCL" in pnames:
            plat = mm.Platform.getPlatformByName("OpenCL")
            # Scan OpenCL platforms 0..3 and prefer NVIDIA/AMD discrete GPU over Intel integrated
            candidates = []
            for pidx in range(4):
                try:
                    sys_t = mm.System()
                    sys_t.addParticle(12.0)
                    ctx = mm.Context(
                        sys_t,
                        mm.VerletIntegrator(0.001),
                        plat,
                        {"OpenCLPlatformIndex": str(pidx), "OpenCLDeviceIndex": "0", "Precision": "mixed"},
                    )
                    dname = plat.getPropertyValue(ctx, "DeviceName")
                    del ctx
                    score = 2 if any(k in dname.upper() for k in ("NVIDIA", "GEFORCE", "RTX", "GTX", "TESLA", "RADEON")) else 1
                    candidates.append((score, str(pidx), dname))
                except Exception:
                    continue
            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                _, best_pidx, best_name = candidates[0]
                return (
                    True,
                    best_name,
                    {"platform": "OpenCL", "OpenCLPlatformIndex": best_pidx, "OpenCLDeviceIndex": "0", "Precision": "mixed"},
                    f"GPU OpenCL explicit-water MD ready ({best_name}).",
                )
        return False, None, {}, "No OpenCL/CUDA GPU detected; Stage B explicit-water MD disabled to protect CPU responsiveness."
    except Exception as exc:
        return False, None, {}, f"GPU probe skipped ({exc}); Stage A fast filter active."


def detect_capabilities(force_refresh: bool = False) -> dict[str, Any]:
    global _CAP_CACHE
    if _CAP_CACHE is not None and not force_refresh:
        return dict(_CAP_CACHE)

    vina_bin = _find_vina_binary()
    has_meeko = False
    try:
        import meeko  # noqa: F401
        has_meeko = True
    except Exception:
        has_meeko = False

    vina_ready = bool(vina_bin and has_meeko and (DATA_3D_DIR / "5K5S_receptor.pdbqt").is_file())
    gpu_ready, gpu_name, gpu_props, md_note = _probe_openmm_gpu()
    if gpu_ready and not (DATA_3D_DIR / "5K5S_chainA_vft.pdb").is_file():
        gpu_ready = False
        md_note = "5K5S VFT receptor PDB missing."

    _CAP_CACHE = {
        "stage_a_rdkit": True,
        "vina_local": vina_ready,
        "vina_bin": str(vina_bin) if vina_bin else None,
        "stage_b_gpu_md": gpu_ready,
        "gpu_name": gpu_name,
        "gpu_props": gpu_props,
        "md_status_note": md_note,
        "assets_ready": (DATA_3D_DIR / "5K5S_vft_pocket.pdb").is_file() and (DATA_3D_DIR / "native_5K5S_TRP.pdb").is_file(),
    }
    return dict(_CAP_CACHE)


# ==================== RECEPTOR GEOMETRY & PDB/SDF HELPERS ====================

def _load_trp_ref(name: str) -> dict[str, np.ndarray]:
    cached = _TRP_REF_CACHE.get(name)
    if cached is not None:
        return cached
    path = DATA_3D_DIR / f"native_{name}_TRP.pdb"
    pts: dict[str, np.ndarray] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            pts[ln[12:16].strip()] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    pts["COOH"] = np.mean([pts["C"], pts["O"], pts["OXT"]], axis=0)
    _TRP_REF_CACHE[name] = pts
    return pts


def _load_pocket_heavy_coords(name: str) -> np.ndarray:
    cached = _POCKET_HEAVY_CACHE.get(name)
    if cached is not None:
        return cached
    path = DATA_3D_DIR / f"{name}_vft_pocket.pdb"
    coords = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM"):
            elem = (ln[76:78].strip() or ln[12:16].strip()[0]).upper()
            if elem != "H":
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    arr = np.asarray(coords, dtype=float)
    _POCKET_HEAVY_CACHE[name] = arr
    return arr


def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid rotation R and translation t mapping P -> Q (minimizing RMSD)."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    P0, Q0 = P - cp, Q - cq
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    t = cq - cp @ R.T
    return R, t


def mol_to_hetatm_pdb(rdmol: Chem.Mol, resname: str = "LIG", chain: str = "L", resseq: int = 901) -> str:
    """Serialize RDKit 3D molecule cleanly to PDB HETATM + CONECT block (UTF-8, pure Python)."""
    block = Chem.MolToPDBBlock(rdmol)
    out = []
    for ln in block.splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            # Standardize to HETATM with residue LIG on chain L for clean 3Dmol.js selection
            ln_fixed = f"HETATM{ln[6:17]}{resname:>3s} {chain}{resseq:4d}{ln[26:]}"
            out.append(ln_fixed)
        elif ln.startswith("CONECT"):
            out.append(ln)
    return "\n".join(out) + "\n"


def build_complex_pdb(pocket_pdb_text: str, ligand_sdf_text: str) -> str:
    """Combine 5K5S VFT pocket PDB + docked/MD ligand SDF into a single PyMOL/3Dmol-ready PDB."""
    rdmol = Chem.MolFromMolBlock(ligand_sdf_text, removeHs=False)
    if rdmol is None:
        return pocket_pdb_text
    rec_lines = [ln for ln in pocket_pdb_text.splitlines() if not ln.startswith("END")]
    lig_pdb = mol_to_hetatm_pdb(rdmol, resname="LIG", chain="L", resseq=901)
    return "\n".join(rec_lines) + "\n" + lig_pdb + "END\n"


def protonate_ph74_rdkit(smiles: str) -> Chem.Mol:
    """Pure-RDKit physiological pH 7.4 zwitterion protonation preserving exact L/D stereochemistry."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    rw = Chem.RWMol(mol)
    Chem.SanitizeMol(rw)

    # 1. Deprotonate neutral carboxylic acids: -C(=O)OH -> -C(=O)[O-]
    pat_cooh = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    for match in rw.GetSubstructMatches(pat_cooh):
        o_atom = rw.GetAtomWithIdx(match[2])
        if o_atom.GetFormalCharge() == 0:
            o_atom.SetFormalCharge(-1)
            o_atom.SetNumExplicitHs(0)

    # 2. Protonate aliphatic primary amines (N-term, Lys, Orn): -NH2 -> -[NH3+]
    pat_nh2 = Chem.MolFromSmarts("[NX3;H2;+0;!$(NC=O);!$(NS=O);!$(N=*);!$(Nc)]")
    for match in rw.GetSubstructMatches(pat_nh2):
        n_atom = rw.GetAtomWithIdx(match[0])
        if n_atom.GetFormalCharge() == 0:
            n_atom.SetFormalCharge(1)
            n_atom.SetNumExplicitHs(3)

    # 3. Protonate Arg guanidinium imine nitrogen: -NH-C(=NH)-NH2 -> -NH-C(=[NH2+])-NH2
    pat_guan = Chem.MolFromSmarts("[NX2;H1;+0]=[CX3]([NX3])[NX3]")
    for match in rw.GetSubstructMatches(pat_guan):
        n_atom = rw.GetAtomWithIdx(match[0])
        if n_atom.GetFormalCharge() == 0:
            n_atom.SetFormalCharge(1)
            n_atom.SetNumExplicitHs(2)

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    return out


# ==================== CALIBRATED 3-TIER VERDICT & 30ns MD EVALUATOR ====================

def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    except (TypeError, ValueError):
        return None


def _pick_metric(d: dict[str, Any] | None, *keys: str) -> float | None:
    if not d:
        return None
    for k in keys:
        if k in d:
            fv = _to_float(d.get(k))
            if fv is not None:
                return fv
    return None


def get_threshold_config(profile: str = "balanced") -> dict[str, Any]:
    prof = profile if profile in MD30_PROFILES else "balanced"
    return {
        "active_profile": prof,
        "layer2_norm_gamma27": LAYER2_NORM_GAMMA27,
        "layer2_cutoffs": LAYER2_CUTOFFS,
        "comp30_norm_gamma27": {
            k: {f: {"mu": v[0], "sd": v[1], "sign": v[2]} for f, v in grp.items()}
            for k, grp in COMP30_NORM_GAMMA27.items()
        },
        "md30_profiles": MD30_PROFILES,
        "md30_qc": MD30_QC_THRESHOLDS,
        "md30_active_cohort_baseline": MD30_ACTIVE_COHORT_BASELINE,
        "md30_matched_pair": MD30_MATCHED_PAIR_THRESHOLDS,
        "legacy_4light": THRESHOLDS,
    }


def _light_status(metric: str, val: float | None) -> str:
    fv = _to_float(val)
    if fv is None:
        return "pending"
    cfg = THRESHOLDS[metric]
    if cfg["higher_better"]:
        if fv >= cfg["pass"]:
            return "green"
        if fv >= cfg["warn"]:
            return "amber"
        return "red"
    if fv <= cfg["pass"]:
        return "green"
    if fv <= cfg["warn"]:
        return "amber"
    return "red"


def compute_comp2_comp3(
    anc_cb_cos: float | None,
    anc_strain_kcal: float | None,
    md_pocket_rmsd_A: float | None = None,
    md_nt_rmsd_final: float | None = None,
) -> dict[str, Any]:
    """Compute frozen gamma-27 standardized Layer-2 scores comp2 (Stage A) and comp3 (Stage A + 24ps)."""
    cb = _to_float(anc_cb_cos)
    st = _to_float(anc_strain_kcal)
    pkt = _to_float(md_pocket_rmsd_A)
    nt = _to_float(md_nt_rmsd_final)

    def _z(key: str, v: float | None) -> float | None:
        if v is None:
            return None
        p = LAYER2_NORM_GAMMA27[key]
        return ((v - p["mu"]) / p["sd"]) * p["sign"]

    z_cb = _z("anc_cb_cos", cb)
    z_st = _z("anc_strain_kcal", st)
    z_pkt = _z("md_pocket_rmsd_A", pkt)
    z_nt = _z("md_nt_rmsd_final", nt)

    comp2 = round(float(z_cb + z_st), 4) if (z_cb is not None and z_st is not None) else None
    comp3 = round(float(comp2 + z_pkt), 4) if (comp2 is not None and z_pkt is not None) else None

    def _score_light(score: float | None, key: str) -> str:
        if score is None:
            return "pending"
        c = LAYER2_CUTOFFS[key]
        if score >= c["green_min"]:
            return "green"
        if score < c["red_max"]:
            return "red"
        return "amber"

    c2_light = _score_light(comp2, "comp2")
    c3_light = _score_light(comp3, "comp3")
    active_name = "comp3" if comp3 is not None else ("comp2" if comp2 is not None else None)
    active_score = comp3 if comp3 is not None else comp2
    active_light = c3_light if comp3 is not None else c2_light

    return {
        "z_cb": round(z_cb, 4) if z_cb is not None else None,
        "z_strain": round(z_st, 4) if z_st is not None else None,
        "z_pkt_24ps": round(z_pkt, 4) if z_pkt is not None else None,
        "z_nt_24ps": round(z_nt, 4) if z_nt is not None else None,
        "comp2": comp2,
        "comp2_light": c2_light,
        "comp3": comp3,
        "comp3_light": c3_light,
        "cascade_comp3_pass": bool(comp3 >= LAYER2_CUTOFFS["comp3"]["cascade_min"]) if comp3 is not None else None,
        "active_score_name": active_name,
        "active_score": active_score,
        "active_light": active_light,
    }


def normalize_md30_dict(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize 30 ns x 3 MD metrics from master CSV, summary CSV, or replicate-aggregated JSON."""
    if not raw:
        return None
    anc_cb = _pick_metric(raw, "anc_cb_cos", "ens_cb_cos")
    anc_st = _pick_metric(raw, "anc_strain_kcal", "ens_strain_kcal")
    dg_mm = _pick_metric(raw, "md30_dG_MMGBSA_mean_kcal", "dG_MMGBSA_mean_kcal")
    dgs = _pick_metric(raw, "md30_dG_plus_strain_mean_kcal", "dG_plus_strain_mean_kcal", "dG_plus_strain_kcal")
    if dgs is None and dg_mm is not None and anc_st is not None:
        dgs = round(dg_mm + anc_st, 2)

    out = {
        "n_reps": int(_to_float(raw.get("n_reps")) or 0) or None,
        "anc_cb_cos": round(anc_cb, 4) if anc_cb is not None else None,
        "anc_strain_kcal": round(anc_st, 3) if anc_st is not None else None,
        "md30_bb_rmsd_mean_A": _pick_metric(raw, "md30_bb_rmsd_mean_A", "bb_rmsd_mean_A"),
        "md30_bb_rmsd_rep_sd_A": _pick_metric(raw, "md30_bb_rmsd_rep_sd_A", "bb_rmsd_rep_sd_A"),
        "md30_pocket_rmsd_mean_A": _pick_metric(raw, "md30_pocket_rmsd_mean_A", "pocket_rmsd_mean_A"),
        "md30_pocket_rmsd_rep_sd_A": _pick_metric(raw, "md30_pocket_rmsd_rep_sd_A", "pocket_rmsd_rep_sd_A"),
        "md30_pocket_rmsd_block_sem_A": _pick_metric(raw, "md30_pocket_rmsd_block_sem_A", "pocket_rmsd_block_sem_A"),
        "md30_nt_rmsd_mean_A": _pick_metric(raw, "md30_nt_rmsd_mean_A", "nt_rmsd_mean_A"),
        "md30_nt_rmsd_rep_sd_A": _pick_metric(raw, "md30_nt_rmsd_rep_sd_A", "nt_rmsd_rep_sd_A"),
        "md30_lobe_open_mean_dA": _pick_metric(raw, "md30_lobe_open_mean_dA", "lobe_open_mean_dA"),
        "md30_dual_anchor_occ_mean": _pick_metric(raw, "md30_dual_anchor_occ_mean", "dual_anchor_occ_mean", "dual_anchor_occ"),
        "md30_dual_anchor_occ_sd": _pick_metric(raw, "md30_dual_anchor_occ_sd", "dual_anchor_occ_sd"),
        "md30_dG_MMGBSA_mean_kcal": dg_mm,
        "md30_dG_MMGBSA_rep_sd_kcal": _pick_metric(raw, "md30_dG_MMGBSA_rep_sd_kcal", "dG_MMGBSA_rep_sd_kcal", "dG_MMGBSA_sd_kcal"),
        "md30_dG_MMGBSA_block_sem_kcal": _pick_metric(raw, "md30_dG_MMGBSA_block_sem_kcal", "dG_MMGBSA_block_sem_kcal"),
        "md30_dG_plus_strain_mean_kcal": dgs,
        "md30_dG_plus_strain_rep_sd_kcal": _pick_metric(raw, "md30_dG_plus_strain_rep_sd_kcal", "dG_plus_strain_rep_sd_kcal"),
        "md30_half_drift_dG_kcal": _pick_metric(raw, "md30_half_drift_dG_kcal", "half_drift_dG_kcal", "mean_half_drift_dG_kcal", "convergence_half_drift_dG_kcal"),
        "md30_half_drift_pkt_A": _pick_metric(raw, "md30_half_drift_pkt_A", "half_drift_pkt_A", "mean_half_drift_pkt_A", "convergence_half_drift_pkt_A"),
    }
    # Require at least one core 30 ns MD metric to be non-null
    core_keys = (
        "md30_dual_anchor_occ_mean",
        "md30_nt_rmsd_mean_A",
        "md30_dG_plus_strain_mean_kcal",
        "md30_pocket_rmsd_mean_A",
        "md30_lobe_open_mean_dA",
    )
    if not any(out[k] is not None for k in core_keys):
        return None
    return out


def evaluate_md30_verdict(
    md30_raw: dict[str, Any] | None,
    anc_cb_cos: float | None = None,
    anc_strain_kcal: float | None = None,
    profile: str = "balanced",
    anchor_type: str = "gamma_zwitterion",
) -> dict[str, Any] | None:
    """Evaluate Layer 3 (30 ns x 3 explicit-water MD, 10-30 ns window) physical gates, QC, and comp30."""
    md30 = normalize_md30_dict(md30_raw)
    if md30 is None:
        return None

    prof_key = profile if profile in MD30_PROFILES else "balanced"
    cfg = MD30_PROFILES[prof_key]

    cb = _to_float(anc_cb_cos) if anc_cb_cos is not None else md30["anc_cb_cos"]
    st = _to_float(anc_strain_kcal) if anc_strain_kcal is not None else md30["anc_strain_kcal"]
    occ = md30["md30_dual_anchor_occ_mean"]
    nt = md30["md30_nt_rmsd_mean_A"]
    pkt = md30["md30_pocket_rmsd_mean_A"]
    lobe = md30["md30_lobe_open_mean_dA"]
    dgs = md30["md30_dG_plus_strain_mean_kcal"]
    if dgs is None and md30["md30_dG_MMGBSA_mean_kcal"] is not None and st is not None:
        dgs = round(md30["md30_dG_MMGBSA_mean_kcal"] + st, 2)
        md30["md30_dG_plus_strain_mean_kcal"] = dgs

    red_reasons: list[str] = []
    amber_reasons: list[str] = []

    # 1. Dual-anchor occupancy (higher better)
    c_occ = cfg["dual_anchor_occ"]
    if occ is None:
        st_occ = "pending"
    elif occ < c_occ["red_max"]:
        st_occ = "red"
        red_reasons.append(f"dual_anchor_occ={occ:.3f} < {c_occ['red_max']:.2f}")
    elif occ < c_occ["green_min"]:
        st_occ = "amber"
        amber_reasons.append(f"dual_anchor_occ={occ:.3f} < {c_occ['green_min']:.2f}")
    else:
        st_occ = "green"

    # 2. N-terminal anchor RMSD (lower better)
    c_nt = cfg["nt_rmsd_mean_A"]
    if nt is None:
        st_nt = "pending"
    elif nt > c_nt["red_min"]:
        st_nt = "red"
        red_reasons.append(f"nt_rmsd={nt:.2f} A > {c_nt['red_min']:.2f} A")
    elif nt > c_nt["green_max"]:
        st_nt = "amber"
        amber_reasons.append(f"nt_rmsd={nt:.2f} A > {c_nt['green_max']:.2f} A")
    else:
        st_nt = "green"

    # 3. Strain-corrected 30 ns MM-GBSA energy (lower better)
    c_dgs = cfg["dG_plus_strain_kcal"]
    if dgs is None:
        st_dgs = "pending"
    elif dgs > c_dgs["red_min"]:
        st_dgs = "red"
        red_reasons.append(f"dG+strain={dgs:.1f} > {c_dgs['red_min']:.1f} kcal/mol")
    elif dgs > c_dgs["green_max"]:
        st_dgs = "amber"
        amber_reasons.append(f"dG+strain={dgs:.1f} > {c_dgs['green_max']:.1f} kcal/mol")
    else:
        st_dgs = "green"

    # 4. VFT lobe opening delta (lower better)
    c_lobe = cfg["lobe_open_dA"]
    if lobe is None:
        st_lobe = "pending"
    elif lobe > c_lobe["red_min"]:
        st_lobe = "red"
        red_reasons.append(f"lobe_open={lobe:+.2f} A > +{c_lobe['red_min']:.2f} A")
    elif lobe > c_lobe["green_max"]:
        st_lobe = "amber"
        amber_reasons.append(f"lobe_open={lobe:+.2f} A > +{c_lobe['green_max']:.2f} A")
    else:
        st_lobe = "green"

    # 5. Stage A pre-organization strain guard
    c_sg = cfg["anc_strain_guard"]
    if st is None:
        st_strain = "pending"
    elif c_sg["red_dgs_min"] is None and st > c_sg["red_strain_min"]:
        st_strain = "red"
        red_reasons.append(f"anc_strain={st:.1f} > {c_sg['red_strain_min']:.1f} kcal/mol")
    elif c_sg["red_dgs_min"] is not None and st > c_sg["red_strain_min"] and (dgs is not None and dgs > c_sg["red_dgs_min"]):
        st_strain = "red"
        red_reasons.append(f"anc_strain={st:.1f} > {c_sg['red_strain_min']:.0f} & dG+strain={dgs:.1f} > {c_sg['red_dgs_min']:.0f}")
    elif st > c_sg["amber_min"]:
        st_strain = "amber"
        amber_reasons.append(f"anc_strain={st:.1f} > {c_sg['amber_min']:.1f} kcal/mol")
    else:
        st_strain = "green"

    # 6. Convergence QC (drift flags block direct GREEN -> downgrade to AMBER)
    drift_dg = md30["md30_half_drift_dG_kcal"]
    drift_pkt = md30["md30_half_drift_pkt_A"]
    rep_sd_dg = md30["md30_dG_MMGBSA_rep_sd_kcal"]
    n_reps = md30["n_reps"]

    qc_flags: list[str] = []
    qc_info_flags: list[str] = []
    if drift_dg is not None and drift_dg > MD30_QC_THRESHOLDS["half_drift_dG_kcal_max"]:
        qc_flags.append(f"QC_DRIFT_DG ({drift_dg:.2f} > {MD30_QC_THRESHOLDS['half_drift_dG_kcal_max']:.1f} kcal/mol)")
    if drift_pkt is not None and drift_pkt > MD30_QC_THRESHOLDS["half_drift_pkt_A_max"]:
        qc_flags.append(f"QC_DRIFT_PKT ({drift_pkt:.3f} > {MD30_QC_THRESHOLDS['half_drift_pkt_A_max']:.2f} A)")
    if rep_sd_dg is not None and rep_sd_dg > MD30_QC_THRESHOLDS["rep_sd_dG_info_max"]:
        qc_info_flags.append(f"QC_INFO_HIGH_REP_SD ({rep_sd_dg:.2f} kcal/mol)")
    if n_reps is not None and n_reps < 3:
        qc_info_flags.append(f"QC_INFO_LT3_REPS (n={n_reps})")
    qc_pass = len(qc_flags) == 0

    # Continuous comp30 scores (frozen gamma-27 normalization)
    val_map = {
        "anc_cb_cos": cb,
        "anc_strain_kcal": st,
        "md30_dG_plus_strain_mean_kcal": dgs,
        "md30_dual_anchor_occ_mean": occ,
        "md30_nt_rmsd_mean_A": nt,
        "md30_lobe_open_mean_dA": lobe,
    }

    def _calc_comp30(spec: dict[str, tuple[float, float, float]]) -> float | None:
        tot = 0.0
        for fk, (mu, sd, sgn) in spec.items():
            v = val_map.get(fk)
            if v is None:
                return None
            tot += ((v - mu) / sd) * sgn
        return round(float(tot), 4)

    comp30_full = _calc_comp30(COMP30_NORM_GAMMA27["full"])
    comp30_pure = _calc_comp30(COMP30_NORM_GAMMA27["pure"])

    lights = {
        "dual_anchor_occ": {
            "value": round(occ, 3) if occ is not None else None,
            "threshold": f"≥ {c_occ['green_min']:.2f} (R < {c_occ['red_max']:.2f})",
            "status": st_occ,
        },
        "nt_rmsd_mean_A": {
            "value": round(nt, 3) if nt is not None else None,
            "threshold": f"≤ {c_nt['green_max']:.2f} Å (R > {c_nt['red_min']:.2f})",
            "status": st_nt,
        },
        "dG_plus_strain_kcal": {
            "value": round(dgs, 2) if dgs is not None else None,
            "threshold": f"≤ {c_dgs['green_max']:.1f} (R > {c_dgs['red_min']:.1f})",
            "status": st_dgs,
        },
        "lobe_open_dA": {
            "value": round(lobe, 3) if lobe is not None else None,
            "threshold": f"≤ +{c_lobe['green_max']:.2f} Å (R > +{c_lobe['red_min']:.2f})",
            "status": st_lobe,
        },
        "anc_strain_guard": {
            "value": round(st, 2) if st is not None else None,
            "threshold": f"≤ {c_sg['amber_min']:.1f} kcal/mol",
            "status": st_strain,
        },
    }

    eval_statuses = [v["status"] for v in lights.values() if v["status"] != "pending"]
    n_red = sum(1 for s in eval_statuses if s == "red")
    n_amber = sum(1 for s in eval_statuses if s == "amber")
    n_green = sum(1 for s in eval_statuses if s == "green")

    qc_downgraded_green = False
    if anchor_type == "no_free_nterm":
        l3_light = "red"
    elif n_red >= 1:
        l3_light = "red"
    elif n_amber == 0 and n_green >= 2:
        if qc_pass:
            l3_light = "green"
        else:
            l3_light = "amber"
            qc_downgraded_green = True
    else:
        l3_light = "amber"

    return {
        "profile": prof_key,
        "l3_light": l3_light,
        "n_evaluated": len(eval_statuses),
        "n_green": n_green,
        "n_amber": n_amber,
        "n_red": n_red,
        "lights": lights,
        "red_reasons": red_reasons,
        "amber_reasons": amber_reasons,
        "qc": {
            "qc_pass": qc_pass,
            "qc_downgraded_green": qc_downgraded_green,
            "qc_flags": qc_flags,
            "qc_info_flags": qc_info_flags,
            "half_drift_dG_kcal": round(drift_dg, 2) if drift_dg is not None else None,
            "half_drift_pkt_A": round(drift_pkt, 3) if drift_pkt is not None else None,
            "rep_sd_dG_kcal": round(rep_sd_dg, 2) if rep_sd_dg is not None else None,
            "n_reps": n_reps,
        },
        "comp30_full": comp30_full,
        "comp30_pure": comp30_pure,
        "metrics": md30,
    }


def evaluate_matched_pair_delta(
    cand_md30_raw: dict[str, Any] | None,
    ref_md30_raw: dict[str, Any] | None = None,
    ref_name: str | None = None,
    cand_name: str | None = None,
) -> dict[str, Any] | None:
    """Compute dual-baseline Delta: (1) vs gamma-12 active cohort median, (2) vs matched parent reference (SAR advisory)."""
    cand = normalize_md30_dict(cand_md30_raw)
    if cand is None:
        return None

    def _diff(a: float | None, b: float | None, ndigits: int = 3) -> float | None:
        if a is None or b is None:
            return None
        return round(float(a - b), ndigits)

    delta_cohort = {
        "baseline_name": "gamma12_active_median",
        "d_dG_plus_strain_kcal": _diff(cand["md30_dG_plus_strain_mean_kcal"], MD30_ACTIVE_COHORT_BASELINE["dG_plus_strain_kcal"], 2),
        "d_pocket_rmsd_A": _diff(cand["md30_pocket_rmsd_mean_A"], MD30_ACTIVE_COHORT_BASELINE["pocket_rmsd_A"], 3),
        "d_nt_rmsd_A": _diff(cand["md30_nt_rmsd_mean_A"], MD30_ACTIVE_COHORT_BASELINE["nt_rmsd_A"], 3),
        "d_lobe_open_dA": _diff(cand["md30_lobe_open_mean_dA"], MD30_ACTIVE_COHORT_BASELINE["lobe_open_dA"], 3),
        "d_dual_anchor_occ": _diff(cand["md30_dual_anchor_occ_mean"], MD30_ACTIVE_COHORT_BASELINE["dual_anchor_occ"], 3),
    }

    is_self = bool(cand_name and ref_name and cand_name.strip().lower() == ref_name.strip().lower())
    ref = normalize_md30_dict(ref_md30_raw) if (ref_md30_raw and not is_self) else None
    if ref is None:
        return {
            "ref_name": ref_name,
            "is_self_reference": is_self,
            "delta_cohort": delta_cohort,
            "delta_parent": None,
            "sar_cliff_level": "SELF_REF" if is_self else "NO_REF",
            "sar_reasons": [],
        }

    dp = {
        "d_dG_plus_strain_kcal": _diff(cand["md30_dG_plus_strain_mean_kcal"], ref["md30_dG_plus_strain_mean_kcal"], 2),
        "d_pocket_rmsd_A": _diff(cand["md30_pocket_rmsd_mean_A"], ref["md30_pocket_rmsd_mean_A"], 3),
        "d_nt_rmsd_A": _diff(cand["md30_nt_rmsd_mean_A"], ref["md30_nt_rmsd_mean_A"], 3),
        "d_lobe_open_dA": _diff(cand["md30_lobe_open_mean_dA"], ref["md30_lobe_open_mean_dA"], 3),
        "d_dual_anchor_occ": _diff(cand["md30_dual_anchor_occ_mean"], ref["md30_dual_anchor_occ_mean"], 3),
        "d_strain_kcal": _diff(cand["anc_strain_kcal"], ref["anc_strain_kcal"], 2),
    }

    mp = MD30_MATCHED_PAIR_THRESHOLDS
    reasons: list[str] = []
    severe = False
    moderate = False
    if dp["d_dG_plus_strain_kcal"] is not None and dp["d_dG_plus_strain_kcal"] >= mp["severe_d_dG_plus_strain_kcal"]:
        severe = True
        reasons.append(f"Δ(dG+strain)={dp['d_dG_plus_strain_kcal']:+.1f} ≥ +{mp['severe_d_dG_plus_strain_kcal']:.0f} kcal/mol")
    if dp["d_nt_rmsd_A"] is not None and dp["d_nt_rmsd_A"] >= mp["severe_d_nt_rmsd_A"]:
        severe = True
        reasons.append(f"Δnt_rmsd={dp['d_nt_rmsd_A']:+.2f} ≥ +{mp['severe_d_nt_rmsd_A']:.2f} Å")
    if dp["d_dual_anchor_occ"] is not None and dp["d_dual_anchor_occ"] <= mp["severe_d_dual_occ"]:
        severe = True
        reasons.append(f"Δdual_occ={dp['d_dual_anchor_occ']:+.2f} ≤ {mp['severe_d_dual_occ']:+.2f}")

    if (
        not severe
        and dp["d_dG_plus_strain_kcal"] is not None
        and dp["d_pocket_rmsd_A"] is not None
        and dp["d_dG_plus_strain_kcal"] >= mp["moderate_d_dG_plus_strain_kcal"]
        and dp["d_pocket_rmsd_A"] >= mp["moderate_d_pkt_rmsd_A"]
    ):
        moderate = True
        reasons.append(f"Δ(dG+strain)={dp['d_dG_plus_strain_kcal']:+.1f} & Δpkt_rmsd={dp['d_pocket_rmsd_A']:+.2f} Å")

    level = "CLIFF_SEVERE" if severe else ("CLIFF_MODERATE" if moderate else "NONE")
    return {
        "ref_name": ref_name,
        "is_self_reference": False,
        "delta_cohort": delta_cohort,
        "delta_parent": dp,
        "sar_cliff_level": level,
        "sar_reasons": reasons,
    }


def combine_three_tier_verdict(
    layer2: dict[str, Any] | None = None,
    layer3: dict[str, Any] | None = None,
    pair_delta: dict[str, Any] | None = None,
    track_a_prob: float | None = None,
    ad_light: str | None = None,
    anchor_type: str = "gamma_zwitterion",
    profile: str = "balanced",
    strict_sar_parent: bool = False,
) -> dict[str, Any]:
    """Unified 3-tier decision combiner (Layer 1 2D -> Layer 2 comp2/comp3 -> Layer 3 30ns x 3 MD + SAR Delta)."""
    p2d = _to_float(track_a_prob)
    pass_2d = bool(p2d >= LAYER2_CUTOFFS["track_a_2d_min"]) if p2d is not None else None

    l2 = layer2 or {}
    l2_light = l2.get("active_light") or "pending"
    has_24ps = l2.get("comp3") is not None
    has_md30 = layer3 is not None

    rescued_by_md30 = False
    caught_by_md30 = False
    sar_escalated = False

    if anchor_type == "no_free_nterm":
        final_light = "red"
        verdict_code = "anchor_blocked"
        decision_layer = "ANCHOR_BLOCKED"
        action = "BLOCKED_NTERM"
    elif has_md30:
        decision_layer = "L3_MD30"
        l3_light = layer3["l3_light"]
        if l3_light == "red":
            final_light = "red"
            if l2_light in ("green", "amber"):
                caught_by_md30 = True
        elif l2_light == "red" and l3_light != "green":
            final_light = "red"
        elif l3_light == "green":
            final_light = "green"
            if l2_light == "red":
                rescued_by_md30 = True
        else:
            final_light = "amber"

        # Optional strict SAR parent escalation (disabled by default to avoid rejecting moderate-potency actives)
        if strict_sar_parent and pair_delta and pair_delta.get("sar_cliff_level") == "CLIFF_SEVERE":
            if final_light == "amber":
                final_light = "red"
                sar_escalated = True
            elif final_light == "green":
                final_light = "amber"
                sar_escalated = True

        if anchor_type == "alpha_peptide" and final_light != "red":
            verdict_code = "non_gamma_caution"
        elif final_light == "green":
            verdict_code = "pass_all_4"
        elif final_light == "red":
            verdict_code = "cliff_alert"
        else:
            verdict_code = "borderline_stress"
        action = (
            "REJECT_PHYSICAL_CLIFF" if final_light == "red"
            else ("RESCUE_3D_CHECK_2D" if (final_light == "green" and pass_2d is False) else ("PRIORITY_SYNTHESIS" if final_light == "green" else "REVIEW_AMBER"))
        )
    else:
        decision_layer = "L2_COMP3_24PS" if has_24ps else "L2_COMP2_STAGE_A"
        final_light = l2_light if l2_light in ("green", "amber", "red") else "amber"
        if anchor_type == "alpha_peptide" and final_light != "red":
            verdict_code = "non_gamma_caution"
        elif final_light == "red":
            verdict_code = "cliff_alert"
        elif final_light == "green":
            verdict_code = "pass_all_4" if has_24ps else "pass_stage_a"
        else:
            verdict_code = "borderline_stress"
        action = (
            "REJECT_PHYSICAL_CLIFF" if final_light == "red"
            else ("PRIORITY_STAGE_B_OR_SYNTHESIS" if final_light == "green" else "REVIEW_AMBER")
        )

    cascade_2d_comp3 = (
        bool(pass_2d and l2.get("cascade_comp3_pass"))
        if (pass_2d is not None and l2.get("cascade_comp3_pass") is not None)
        else None
    )

    rec_zh_map = {
        "PRIORITY_SYNTHESIS": "绿灯优先推荐：通过平衡态物理滤网与收敛 QC，可优先进入湿实验合成/验证。",
        "PRIORITY_STAGE_B_OR_SYNTHESIS": "Layer 2 绿灯通过：冻结连续综合分优异，可进入 24ps/30ns 显式水精修或优先备选。",
        "RESCUE_3D_CHECK_2D": "3D 物理绿灯（2D 评分偏低）：可能为 2D 漏报活性肽，建议结合骨架与感官分复核。",
        "REVIEW_AMBER": "黄灯灰区复核：存在中度应力、收敛漂移或边界特征，建议与同母核参比对照后再决策。",
        "REJECT_PHYSICAL_CLIFF": "红灯高危悬崖淘汰：检测到脱锚、构象应变/结合能恶化或 VFT 瓣膜张开，高概率 2D 假阳性。",
        "BLOCKED_NTERM": "N-端游离头基受阻：不适用经典正构 L-Trp 锚定路径。",
    }
    rec_en_map = {
        "PRIORITY_SYNTHESIS": "Green priority lead: passed equilibrium physical filter and convergence QC; prioritize for synthesis.",
        "PRIORITY_STAGE_B_OR_SYNTHESIS": "Layer 2 green pass: strong frozen composite score; advance to MD refinement or top shortlist.",
        "RESCUE_3D_CHECK_2D": "3D green despite low 2D score: candidate 2D false-negative rescue; review scaffold & sensory rank.",
        "REVIEW_AMBER": "Amber review zone: moderate stress, convergence drift, or borderline score; compare with parent reference.",
        "REJECT_PHYSICAL_CLIFF": "Red cliff reject: anchor collapse, net energy penalty, or VFT lobe opening; high-risk 2D false positive.",
        "BLOCKED_NTERM": "Free N-terminus blocked: canonical L-Trp orthosteric anchoring unavailable.",
    }

    return {
        "profile": profile if profile in MD30_PROFILES else "balanced",
        "decision_layer": decision_layer,
        "final_light": final_light,
        "verdict_code": verdict_code,
        "action": action,
        "rescued_by_md30": rescued_by_md30,
        "caught_by_md30": caught_by_md30,
        "sar_escalated": sar_escalated,
        "layer1_2d": {
            "casr_prob": round(p2d, 4) if p2d is not None else None,
            "ad_light": ad_light,
            "pass_2d_0610": pass_2d,
            "cascade_2d_comp3_pass": cascade_2d_comp3,
        },
        "layer2": l2,
        "layer3_md30": layer3,
        "layer3b_pair_delta": pair_delta,
        "recommendation_zh": rec_zh_map[action],
        "recommendation_en": rec_en_map[action],
    }


def evaluate_four_lights(
    anc_cb_cos: float | None,
    anc_strain_kcal: float | None,
    md_pocket_rmsd_A: float | None = None,
    md_nt_rmsd_final: float | None = None,
    anchor_type: str = "gamma_zwitterion",
    md30: dict[str, Any] | None = None,
    pair_delta: dict[str, Any] | None = None,
    track_a_prob: float | None = None,
    ad_light: str | None = None,
    profile: str = "balanced",
    strict_sar_parent: bool = False,
) -> dict[str, Any]:
    """Evaluate calibrated 3-tier verdict while preserving legacy 4-light telemetry for backward compatibility."""
    lights = {
        "anc_cb_cos": {
            "value": round(float(anc_cb_cos), 3) if _to_float(anc_cb_cos) is not None else None,
            "threshold": "≥ 0.95 (μ=0.953)",
            "status": _light_status("anc_cb_cos", anc_cb_cos),
        },
        "anc_strain_kcal": {
            "value": round(float(anc_strain_kcal), 2) if _to_float(anc_strain_kcal) is not None else None,
            "threshold": "≤ 18.0 kcal/mol (μ=20.6)",
            "status": _light_status("anc_strain_kcal", anc_strain_kcal),
        },
        "md_pocket_rmsd_A": {
            "value": round(float(md_pocket_rmsd_A), 3) if _to_float(md_pocket_rmsd_A) is not None else None,
            "threshold": "24ps ≤ 1.08 Å (μ=1.073)",
            "status": _light_status("md_pocket_rmsd_A", md_pocket_rmsd_A),
        },
        "md_nt_rmsd_final": {
            "value": round(float(md_nt_rmsd_final), 3) if _to_float(md_nt_rmsd_final) is not None else None,
            "threshold": "24ps ≤ 1.00 Å (参考)",
            "status": _light_status("md_nt_rmsd_final", md_nt_rmsd_final),
        },
    }

    statuses = [v["status"] for v in lights.values()]
    evaluated = [s for s in statuses if s != "pending"]
    legacy_n_green = sum(1 for s in evaluated if s == "green")
    legacy_n_amber = sum(1 for s in evaluated if s == "amber")
    legacy_n_red = sum(1 for s in evaluated if s == "red")
    has_md = lights["md_pocket_rmsd_A"]["status"] != "pending"

    if anchor_type == "no_free_nterm":
        legacy_code = "anchor_blocked"
    elif anchor_type == "alpha_peptide":
        legacy_code = "non_gamma_caution" if legacy_n_red == 0 else "cliff_alert"
    elif legacy_n_red > 0:
        legacy_code = "cliff_alert"
    elif legacy_n_amber > 0:
        legacy_code = "borderline_stress"
    elif has_md and legacy_n_green == 4:
        legacy_code = "pass_all_4"
    elif (not has_md) and legacy_n_green == 2:
        legacy_code = "pass_stage_a"
    else:
        legacy_code = "borderline_stress"

    # Calibrated Layer 2 + Layer 3 + Layer 3B 3-tier evaluation
    l2 = compute_comp2_comp3(anc_cb_cos, anc_strain_kcal, md_pocket_rmsd_A, md_nt_rmsd_final)
    l3 = (
        evaluate_md30_verdict(md30, anc_cb_cos=anc_cb_cos, anc_strain_kcal=anc_strain_kcal, profile=profile, anchor_type=anchor_type)
        if md30 is not None
        else None
    )
    three_tier = combine_three_tier_verdict(
        layer2=l2,
        layer3=l3,
        pair_delta=pair_delta,
        track_a_prob=track_a_prob,
        ad_light=ad_light,
        anchor_type=anchor_type,
        profile=profile,
        strict_sar_parent=strict_sar_parent,
    )

    # Active counts reflect Layer 3 (30ns MD) when present, else Layer 2 / legacy diagnostic lights
    if l3 is not None:
        n_eval = l3["n_evaluated"]
        n_green = l3["n_green"]
        n_amber = l3["n_amber"]
        n_red = l3["n_red"]
    else:
        n_eval = len(evaluated)
        n_green = legacy_n_green
        n_amber = legacy_n_amber
        n_red = legacy_n_red

    return {
        "verdict_code": three_tier["verdict_code"],
        "final_light": three_tier["final_light"],
        "decision_layer": three_tier["decision_layer"],
        "action": three_tier["action"],
        "profile": three_tier["profile"],
        "has_stage_b_md": has_md,
        "has_md30": l3 is not None,
        "anchor_type": anchor_type,
        "n_evaluated": n_eval,
        "n_green": n_green,
        "n_amber": n_amber,
        "n_red": n_red,
        "comp2": l2["comp2"],
        "comp2_light": l2["comp2_light"],
        "comp3": l2["comp3"],
        "comp3_light": l2["comp3_light"],
        "cascade_comp3_pass": l2["cascade_comp3_pass"],
        "comp30_full": l3["comp30_full"] if l3 else None,
        "comp30_pure": l3["comp30_pure"] if l3 else None,
        "qc_pass": l3["qc"]["qc_pass"] if l3 else None,
        "qc_flags": l3["qc"]["qc_flags"] if l3 else [],
        "sar_cliff_level": pair_delta["sar_cliff_level"] if pair_delta else None,
        "rescued_by_md30": three_tier["rescued_by_md30"],
        "caught_by_md30": three_tier["caught_by_md30"],
        "recommendation_zh": three_tier["recommendation_zh"],
        "recommendation_en": three_tier["recommendation_en"],
        "lights": lights,
        "three_tier": three_tier,
        "legacy_4light": {
            "verdict_code": legacy_code,
            "n_green": legacy_n_green,
            "n_amber": legacy_n_amber,
            "n_red": legacy_n_red,
        },
    }


# ==================== STAGE A: FAST N-TERM ANCHORED FILTER ====================

def _find_anchor_atoms(rdmol: Chem.Mol) -> tuple[str, tuple[int, int, list[int], int | None] | None]:
    """Identify canonical N-term zwitterion or alpha-peptide headgroup atoms (N, CA, CO/COO-, CB)."""
    is_gamma = bool(rdmol.HasSubstructMatch(PAT_GAMMA_GLU))
    matches = rdmol.GetSubstructMatches(PAT_NTERM_ZWIT)
    anchor_type = "gamma_zwitterion" if (matches and is_gamma) else ("zwitterion_nterm" if matches else "")
    if not matches:
        matches = rdmol.GetSubstructMatches(PAT_NTERM_ALPHA)
        anchor_type = "alpha_peptide" if matches else "no_free_nterm"
    if not matches:
        return "no_free_nterm", None

    # Prefer the match whose CA carries a Cbeta carbon (for amino acids / peptides)
    best_m = matches[0]
    for m in matches:
        ca_atom = rdmol.GetAtomWithIdx(m[1])
        if any(nb.GetAtomicNum() == 6 and nb.GetIdx() != m[2] for nb in ca_atom.GetNeighbors()):
            best_m = m
            break

    n_idx, ca_idx, c_idx = best_m[0], best_m[1], best_m[2]
    o_idxs = [nb.GetIdx() for nb in rdmol.GetAtomWithIdx(c_idx).GetNeighbors() if nb.GetAtomicNum() == 8]
    cooh_idxs = [c_idx] + o_idxs if o_idxs else [c_idx]
    cb_idx = None
    for nb in rdmol.GetAtomWithIdx(ca_idx).GetNeighbors():
        if nb.GetIdx() not in (n_idx, c_idx) and nb.GetAtomicNum() > 1:
            cb_idx = nb.GetIdx()
            break
    return anchor_type, (n_idx, ca_idx, cooh_idxs, cb_idx)


def _run_local_vina_score(
    mol_aligned: Chem.Mol,
    receptor_name: str,
    vina_bin: Path,
) -> tuple[float | None, float | None, float | None]:
    """Run fast local_only Vina scoring in a pure-ASCII temp directory (Windows Unicode path safe!)."""
    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prep = MoleculePreparation(rigidify_bonds_smarts=["[C](=[O])-[N]"], rigidify_bonds_indices=[[0, 1]])
        setups = prep.prepare(mol_aligned)
        lig_pdbqt, ok, _ = PDBQTWriterLegacy.write_string(setups[0])
        if not ok:
            return None, None, None

        rec_src = DATA_3D_DIR / f"{receptor_name}_receptor.pdbqt"
        if not rec_src.is_file():
            return None, None, None

        with tempfile.TemporaryDirectory(prefix="kl3d_") as tmp:
            td = Path(tmp)
            rec_dst = td / "rec.pdbqt"
            lig_dst = td / "lig.pdbqt"
            out_dst = td / "out.pdbqt"
            shutil.copy2(rec_src, rec_dst)
            lig_dst.write_text(lig_pdbqt, encoding="utf-8")

            # Rigid anchored score_only + local_only Vina
            def _exec(args: list[str]) -> str:
                cp = subprocess.run(
                    [str(vina_bin)] + args,
                    cwd=str(td),
                    capture_output=True,
                    text=True,
                    timeout=25,
                )
                return cp.stdout + "\n" + cp.stderr

            out_sc = _exec(["--receptor", "rec.pdbqt", "--ligand", "lig.pdbqt", "--autobox", "--score_only"])
            out_loc = _exec(["--receptor", "rec.pdbqt", "--ligand", "lig.pdbqt", "--autobox", "--local_only", "--out", "out.pdbqt"])
            out_vin = _exec(["--receptor", "rec.pdbqt", "--ligand", "out.pdbqt", "--autobox", "--scoring", "vinardo", "--score_only"]) if out_dst.is_file() else ""

            def _parse_aff(txt: str) -> float | None:
                m = re.search(r"Estimated Free Energy of Binding\s*:\s*([+-]?\d+\.\d+)", txt)
                if m:
                    return float(m.group(1))
                m2 = re.search(r"Affinity:\s*([+-]?\d+\.\d+)", txt)
                return float(m2.group(1)) if m2 else None

            return _parse_aff(out_sc), _parse_aff(out_loc), _parse_aff(out_vin)
    except Exception:
        return None, None, None


def run_stage_a_filter(
    smiles: str,
    label: str = "Query",
    n_confs: int = 84,
    use_vina: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run P1.5 Stage A N-terminal anchored physical filter across 5K5S & 7M3G VFT pockets."""
    t0 = time.perf_counter()
    caps = detect_capabilities()

    def _prog(pct: int, msg: str):
        if progress_cb:
            progress_cb(pct, msg)

    _prog(8, "Protonating ligand to pH 7.4 zwitterion and identifying N-terminal headgroup...")
    mol_ph74 = protonate_ph74_rdkit(smiles)
    smiles_ph74 = Chem.MolToSmiles(mol_ph74, isomericSmiles=True, canonical=True)
    n_heavy = mol_ph74.GetNumHeavyAtoms()

    anchor_type, anchor_info = _find_anchor_atoms(mol_ph74)
    pocket_pdb_5k5s = (DATA_3D_DIR / "5K5S_vft_pocket.pdb").read_text(encoding="utf-8")
    trp_5k5s_pdb = (DATA_3D_DIR / "native_5K5S_TRP.pdb").read_text(encoding="utf-8")

    if anchor_info is None:
        # N-terminus blocked (e.g., N-glycosylated or N-acetylated) -> return clear diagnostic
        verdict = evaluate_four_lights(None, None, None, None, anchor_type="no_free_nterm")
        _prog(100, "Completed diagnostic: free N-terminal headgroup blocked/absent.")
        return {
            "source": "live_stage_a",
            "label": label,
            "smiles": smiles,
            "smiles_ph74": smiles_ph74,
            "n_heavy": n_heavy,
            "anchor_found": False,
            "anchor_type": "no_free_nterm",
            "verdict": verdict,
            "stage_a": {},
            "stage_b": None,
            "ligand_sdf": None,
            "receptor_pocket_pdb": pocket_pdb_5k5s,
            "native_trp_pdb": trp_5k5s_pdb,
            "complex_pdb": None,
            "explicit_water": None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }

    n_idx, ca_idx, cooh_idxs, cb_idx = anchor_info

    _prog(22, f"Generating stereochemical ETKDGv3 + MMFF94s 3D conformer ensemble ({n_confs} trials)...")
    mol_h = Chem.AddHs(mol_ph74)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261212
    params.numThreads = 0
    params.pruneRmsThresh = 0.45
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(30, n_confs // 2), params=params))
    if not cids:
        raise ValueError("Failed to embed 3D conformers for this SMILES.")

    # Multithreaded C++ MMFF94s conformer optimization (3-5x faster than serial Python loop; UFF fallback)
    conf_energies: dict[int, float] = {}
    try:
        mmff_res = AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=300, mmffVariant="MMFF94s")
    except Exception:
        mmff_res = [(-1, 0.0)] * len(cids)

    missing_cids: list[int] = []
    for cid, (status, energy) in zip(cids, mmff_res):
        if status != -1 and math.isfinite(float(energy)):
            conf_energies[cid] = float(energy)
        else:
            missing_cids.append(cid)

    if missing_cids:
        try:
            uff_res = AllChem.UFFOptimizeMoleculeConfs(mol_h, numThreads=0, maxIters=300)
            for cid, (status, energy) in zip(cids, uff_res):
                if cid not in conf_energies:
                    conf_energies[cid] = float(energy) if (status != -1 and math.isfinite(float(energy))) else 0.0
        except Exception:
            for cid in missing_cids:
                conf_energies[cid] = 0.0

    e_min = min(conf_energies.values()) if conf_energies else 0.0
    heavy_idxs = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    nterm_set = {n_idx, ca_idx, *cooh_idxs}
    tail_heavy = [i for i in heavy_idxs if i not in nterm_set]

    rec_metrics: dict[str, dict[str, Any]] = {}
    best_5k5s_mol: Chem.Mol | None = None

    for r_idx, rname in enumerate(("5K5S", "7M3G")):
        _prog(45 + r_idx * 20, f"Kabsch N-terminal anchoring & steric clash scan on {rname} VFT pocket...")
        trp = _load_trp_ref(rname)
        rec_heavy = _load_pocket_heavy_coords(rname)
        Q = np.vstack([trp["N"], trp["CA"], trp["COOH"]])
        v_trp_cb = trp["CB"] - trp["CA"]
        v_trp_cb = v_trp_cb / (np.linalg.norm(v_trp_cb) + 1e-9)

        best_rec = None
        clash_free24 = 0
        for cid in cids:
            conf = mol_h.GetConformer(cid)
            coords = np.array(conf.GetPositions(), dtype=float)
            p_n = coords[n_idx]
            p_ca = coords[ca_idx]
            p_co = coords[cooh_idxs].mean(axis=0)
            P = np.vstack([p_n, p_ca, p_co])
            R, t = _kabsch_align(P, Q)
            aligned = coords @ R.T + t

            if cb_idx is not None:
                v_cb = aligned[cb_idx] - aligned[ca_idx]
                cb_cos = float(np.dot(v_cb / (np.linalg.norm(v_cb) + 1e-9), v_trp_cb))
            else:
                cb_cos = 1.0

            # Heavy-atom steric overlap penalty against receptor pocket (<2.4 A)
            if tail_heavy:
                d_mat = np.linalg.norm(aligned[tail_heavy][:, None, :] - rec_heavy[None, :, :], axis=2)
                d_min = np.min(d_mat, axis=1)
                pen24 = float(np.sum(np.maximum(0.0, 2.4 - d_min) ** 2))
                if float(np.min(d_min)) >= 2.4:
                    clash_free24 += 1
            else:
                pen24 = 0.0
                clash_free24 += 1

            strain = max(0.0, conf_energies[cid] - e_min)
            # Steric hard-wall priority (matches verified P1.5 protocol: avoid protein-wall overlap first, forcing strained poses when bulky)
            rank_loss = pen24 * 100.0 + strain * 0.02 + max(0.0, 1.0 - cb_cos) * 2.0
            if best_rec is None or rank_loss < best_rec["rank_loss"]:
                best_rec = {
                    "cid": cid,
                    "rank_loss": rank_loss,
                    "cb_cos": cb_cos,
                    "clash_pen": pen24,
                    "strain": strain,
                    "aligned": aligned,
                }

        assert best_rec is not None
        # Export single-conformer aligned RDKit molecule cleanly
        m_al = Chem.Mol(mol_h)
        m_al.RemoveAllConformers()
        c_new = Chem.Conformer(mol_h.GetNumAtoms())
        for ai, xyz in enumerate(best_rec["aligned"]):
            c_new.SetAtomPosition(ai, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        m_al.AddConformer(c_new, assignId=True)

        rig_vina, loc_vina, loc_vinardo = None, None, None
        if use_vina and caps["vina_local"] and caps["vina_bin"]:
            _prog(55 + r_idx * 20, f"Running local AutoDock Vina anchored scoring on {rname}...")
            rig_vina, loc_vina, loc_vinardo = _run_local_vina_score(m_al, rname, Path(caps["vina_bin"]))

        rec_metrics[rname] = {
            "cb_cos": round(best_rec["cb_cos"], 4),
            "strain_kcal": round(best_rec["strain"], 2),
            "clash_pen": round(best_rec["clash_pen"], 3),
            "clash_free24_frac": round(clash_free24 / max(1, len(cids)), 4),
            "rigid_anc_vina": round(rig_vina, 3) if rig_vina is not None else None,
            "local_anc_vina": round(loc_vina, 3) if loc_vina is not None else None,
            "local_anc_vinardo": round(loc_vinardo, 3) if loc_vinardo is not None else None,
        }
        if rname == "5K5S":
            best_5k5s_mol = m_al

    ens_cb_cos = round((rec_metrics["5K5S"]["cb_cos"] + rec_metrics["7M3G"]["cb_cos"]) / 2.0, 4)
    ens_strain = round((rec_metrics["5K5S"]["strain_kcal"] + rec_metrics["7M3G"]["strain_kcal"]) / 2.0, 2)
    ens_clash = round((rec_metrics["5K5S"]["clash_pen"] + rec_metrics["7M3G"]["clash_pen"]) / 2.0, 3)
    v_vals = [rec_metrics[r]["local_anc_vina"] for r in ("5K5S", "7M3G") if rec_metrics[r]["local_anc_vina"] is not None]
    ens_loc_vina = round(float(np.mean(v_vals)), 3) if v_vals else None

    assert best_5k5s_mol is not None
    ligand_sdf = Chem.MolToMolBlock(best_5k5s_mol)
    complex_pdb = build_complex_pdb(pocket_pdb_5k5s, ligand_sdf)
    verdict = evaluate_four_lights(ens_cb_cos, ens_strain, None, None, anchor_type=anchor_type)

    _prog(100, "Stage A physical filter complete.")
    return {
        "source": "live_stage_a",
        "label": label,
        "smiles": smiles,
        "smiles_ph74": smiles_ph74,
        "n_heavy": n_heavy,
        "n_confs_eval": len(cids),
        "anchor_found": True,
        "anchor_type": anchor_type,
        "verdict": verdict,
        "stage_a": {
            "ens_cb_cos": ens_cb_cos,
            "ens_strain_kcal": ens_strain,
            "ens_clash_pen": ens_clash,
            "ens_local_vina": ens_loc_vina,
            "k5": rec_metrics["5K5S"],
            "m7": rec_metrics["7M3G"],
        },
        "stage_b": None,
        "ligand_sdf": ligand_sdf,
        "receptor_pocket_pdb": pocket_pdb_5k5s,
        "native_trp_pdb": trp_5k5s_pdb,
        "complex_pdb": complex_pdb,
        "explicit_water": None,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ==================== STAGE B: GPU EXPLICIT-WATER TIP3P MD + 4-COMP MM-GBSA ====================

def _openff_mol_to_openmm_xml(rdmol: Chem.Mol, resname: str = "LIG"):
    import openmm as mm
    from openmm import app, unit
    from openff.toolkit import ForceField as OFFForceField, Molecule

    off_mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
    off_mol.assign_partial_charges("openff-gnn-am1bcc-0.1.0-rc.3.pt")
    off_ff = OFFForceField("openff_unconstrained-2.2.1.offxml")
    interchange = off_ff.create_interchange(off_mol.to_topology(), charge_from_molecules=[off_mol])
    lig_sys = interchange.to_openmm(combine_nonbonded_forces=True)

    top = app.Topology()
    chain = top.addChain("L")
    res = top.addResidue(resname, chain)
    atom_names, om_atoms, elem_counts = [], [], {}
    for a in off_mol.atoms:
        sym = a.symbol
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        aname = f"{sym}{elem_counts[sym]}"
        atom_names.append(aname)
        om_atoms.append(top.addAtom(aname, app.Element.getByAtomicNumber(a.atomic_number), res))
    for b in off_mol.bonds:
        top.addBond(om_atoms[b.atom1_index], om_atoms[b.atom2_index])

    conf = rdmol.GetConformer(0)
    pos = [
        mm.Vec3(conf.GetAtomPosition(i).x / 10.0, conf.GetAtomPosition(i).y / 10.0, conf.GetAtomPosition(i).z / 10.0)
        for i in range(rdmol.GetNumAtoms())
    ] * unit.nanometer

    root = ET.Element("ForceField")
    atypes = ET.SubElement(root, "AtomTypes")
    residues = ET.SubElement(root, "Residues")
    r_el = ET.SubElement(residues, "Residue", name=resname)
    type_names = [f"{resname}_{i}" for i in range(len(om_atoms))]
    for i, a in enumerate(off_mol.atoms):
        mass = lig_sys.getParticleMass(i).value_in_unit(unit.dalton)
        ET.SubElement(atypes, "Type", name=type_names[i], **{"class": type_names[i]}, element=a.symbol, mass=f"{mass:.6f}")
        ET.SubElement(r_el, "Atom", name=atom_names[i], type=type_names[i])
    for b in off_mol.bonds:
        ET.SubElement(r_el, "Bond", atomName1=atom_names[b.atom1_index], atomName2=atom_names[b.atom2_index])

    hb_el = ET.SubElement(root, "HarmonicBondForce")
    ha_el = ET.SubElement(root, "HarmonicAngleForce")
    pt_el = ET.SubElement(root, "PeriodicTorsionForce", ordering="smirnoff")
    nb_el = ET.SubElement(root, "NonbondedForce", coulomb14scale="0.8333333333333334", lj14scale="0.5")

    adj = {i: set() for i in range(len(om_atoms))}
    for b in off_mol.bonds:
        adj[b.atom1_index].add(b.atom2_index)
        adj[b.atom2_index].add(b.atom1_index)

    proper_map: dict[tuple[int, int, int, int], list] = {}
    improper_trefoils: dict[tuple[int, tuple[int, ...]], dict] = {}
    for f in lig_sys.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            for idx in range(f.getNumBonds()):
                i, j, r0, k = f.getBondParameters(idx)
                ET.SubElement(hb_el, "Bond", type1=type_names[i], type2=type_names[j],
                              length=f"{r0.value_in_unit(unit.nanometer):.8f}",
                              k=f"{k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2):.4f}")
        elif isinstance(f, mm.HarmonicAngleForce):
            for idx in range(f.getNumAngles()):
                i, j, k_idx, th0, k = f.getAngleParameters(idx)
                ET.SubElement(ha_el, "Angle", type1=type_names[i], type2=type_names[j], type3=type_names[k_idx],
                              angle=f"{th0.value_in_unit(unit.radian):.8f}",
                              k=f"{k.value_in_unit(unit.kilojoule_per_mole / unit.radian**2):.4f}")
        elif isinstance(f, mm.PeriodicTorsionForce):
            for idx in range(f.getNumTorsions()):
                i, j, k_idx, l_idx, per, phase, k = f.getTorsionParameters(idx)
                kv = k.value_in_unit(unit.kilojoule_per_mole)
                if abs(kv) < 1e-12:
                    continue
                is_prop = (j in adj[i]) and (k_idx in adj[j]) and (l_idx in adj[k_idx])
                ph = phase.value_in_unit(unit.radian)
                if is_prop:
                    proper_map.setdefault((i, j, k_idx, l_idx), []).append((per, ph, kv))
                else:
                    quad = [i, j, k_idx, l_idx]
                    center = next(a for a in quad if all(o in adj[a] for o in quad if o != a))
                    others = tuple(sorted(a for a in quad if a != center))
                    rec = improper_trefoils.setdefault((center, others), {"quad": (center, others[0], others[1], others[2]), "terms": []})
                    sig = (per, round(ph, 6), round(kv, 6))
                    if sig not in [t[3] for t in rec["terms"]]:
                        rec["terms"].append((per, ph, kv, sig))
        elif isinstance(f, mm.NonbondedForce):
            for i in range(f.getNumParticles()):
                q, sig, eps = f.getParticleParameters(i)
                ET.SubElement(nb_el, "Atom", type=type_names[i],
                              charge=f"{q.value_in_unit(unit.elementary_charge):.8f}",
                              sigma=f"{sig.value_in_unit(unit.nanometer):.8f}",
                              epsilon=f"{eps.value_in_unit(unit.kilojoule_per_mole):.8f}")

    for (i, j, k_idx, l_idx), terms in proper_map.items():
        attrs = {"type1": type_names[i], "type2": type_names[j], "type3": type_names[k_idx], "type4": type_names[l_idx]}
        for ti, (per, ph, kv) in enumerate(terms, start=1):
            attrs[f"periodicity{ti}"] = str(per)
            attrs[f"phase{ti}"] = f"{ph:.8f}"
            attrs[f"k{ti}"] = f"{kv:.6f}"
        ET.SubElement(pt_el, "Proper", **attrs)
    for rec in improper_trefoils.values():
        i, j, k_idx, l_idx = rec["quad"]
        attrs = {"type1": type_names[i], "type2": type_names[j], "type3": type_names[k_idx], "type4": type_names[l_idx]}
        for ti, (per, ph, kv, _) in enumerate(rec["terms"], start=1):
            attrs[f"periodicity{ti}"] = str(per)
            attrs[f"phase{ti}"] = f"{ph:.8f}"
            attrs[f"k{ti}"] = f"{kv:.6f}"
        ET.SubElement(pt_el, "Improper", **attrs)

    return ET.tostring(root, encoding="unicode"), top, pos


def _build_4comp_gbsa_contexts(ff_vac, top, plat, props):
    import openmm as mm
    from openmm import app, unit

    sys_full = ff_vac.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    nb_full = [f for f in sys_full.getForces() if isinstance(f, mm.NonbondedForce)][0]
    for f in sys_full.getForces():
        f.setForceGroup(1 if isinstance(f, mm.NonbondedForce) else 0)

    gbsa_full = mm.GBSAOBCForce()
    gbsa_full.setSoluteDielectric(1.0)
    gbsa_full.setSolventDielectric(78.5)
    gbsa_full.setSurfaceAreaEnergy(2.25936 * unit.kilojoule_per_mole / unit.nanometer**2)
    gbsa_full.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)

    gbsa_pol = mm.GBSAOBCForce()
    gbsa_pol.setSoluteDielectric(1.0)
    gbsa_pol.setSolventDielectric(78.5)
    gbsa_pol.setSurfaceAreaEnergy(0.0 * unit.kilojoule_per_mole / unit.nanometer**2)
    gbsa_pol.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)

    for i, atom in enumerate(top.atoms()):
        q, _, _ = nb_full.getParticleParameters(i)
        anum = atom.element.atomic_number if atom.element is not None else 6
        rad, sc = OBC2_PARAMS.get(anum, (0.170, 0.72))
        gbsa_full.addParticle(q, rad * unit.nanometer, sc)
        gbsa_pol.addParticle(q, rad * unit.nanometer, sc)
    gbsa_full.setForceGroup(2)
    gbsa_pol.setForceGroup(3)
    sys_full.addForce(gbsa_full)
    sys_full.addForce(gbsa_pol)

    sys_vdw = ff_vac.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=app.HBonds)
    nb_vdw = [f for f in sys_vdw.getForces() if isinstance(f, mm.NonbondedForce)][0]
    for i in range(nb_vdw.getNumParticles()):
        _, sig, eps = nb_vdw.getParticleParameters(i)
        nb_vdw.setParticleParameters(i, 0.0, sig, eps)
    for idx in range(nb_vdw.getNumExceptions()):
        p1, p2, _, sig, eps = nb_vdw.getExceptionParameters(idx)
        nb_vdw.setExceptionParameters(idx, p1, p2, 0.0, sig, eps)
    for f in sys_vdw.getForces():
        f.setForceGroup(1 if isinstance(f, mm.NonbondedForce) else 0)

    return (
        mm.Context(sys_full, mm.VerletIntegrator(0.001), plat, props),
        mm.Context(sys_vdw, mm.VerletIntegrator(0.001), plat, props),
    )


# ==================== EXPLICIT-WATER GEOMETRY, BRIDGES & GZIP CACHE ====================

_WS_SHIFTS_27 = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=float,
)


def _wrap_wigner_seitz(pts_A: np.ndarray, center_A: np.ndarray, box_A: np.ndarray) -> np.ndarray:
    """Exact minimum-image wrapping into the Wigner-Seitz Voronoi cell (rhombic dodecahedron or triclinic)."""
    if len(pts_A) == 0:
        return pts_A.copy()
    box_inv = np.linalg.inv(box_A)
    frac = (pts_A - center_A) @ box_inv
    frac -= np.round(frac)
    base = frac @ box_A
    shift_vecs = _WS_SHIFTS_27 @ box_A  # (27, 3)

    out = np.empty_like(base)
    chunk = 4096
    for start in range(0, len(base), chunk):
        sub = base[start : start + chunk]
        cand = sub[:, None, :] + shift_vecs[None, :, :]
        d2 = np.sum(cand * cand, axis=2)
        best = np.argmin(d2, axis=1)
        out[start : start + chunk] = cand[np.arange(len(sub)), best]
    return out + center_A


def _voronoi_box_edges(box_A: np.ndarray, center_A: np.ndarray) -> list[list[list[float]]]:
    """Compute exact Wigner-Seitz polyhedron wireframe edges (24 edges for rhombic dodecahedron) in Angstroms."""
    try:
        from scipy.spatial import Voronoi

        pts = _WS_SHIFTS_27 @ box_A
        vor = Voronoi(pts)
        origin_idx = 13  # (0, 0, 0) in _WS_SHIFTS_27
        edge_pairs: set[tuple[int, int]] = set()
        for (p1, p2), rv in zip(vor.ridge_points, vor.ridge_vertices):
            if origin_idx in (p1, p2) and -1 not in rv:
                for a, b in zip(rv, rv[1:] + rv[:1]):
                    edge_pairs.add((min(a, b), max(a, b)))
        edges = []
        for a, b in sorted(edge_pairs):
            va = vor.vertices[a] + center_A
            vb = vor.vertices[b] + center_A
            edges.append([[round(float(va[0]), 2), round(float(va[1]), 2), round(float(va[2]), 2)],
                          [round(float(vb[0]), 2), round(float(vb[1]), 2), round(float(vb[2]), 2)]])
        if edges:
            return edges
    except Exception:
        pass

    # Fallback: 12 edges of the parallelepiped centered at center_A
    a, b, c = box_A[0], box_A[1], box_A[2]
    o = center_A - 0.5 * (a + b + c)
    corners = [
        o, o + a, o + b, o + a + b,
        o + c, o + a + c, o + b + c, o + a + b + c,
    ]
    idx_pairs = [
        (0, 1), (0, 2), (1, 3), (2, 3),
        (4, 5), (4, 6), (5, 7), (6, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    return [
        [[round(float(corners[i][0]), 2), round(float(corners[i][1]), 2), round(float(corners[i][2]), 2)],
         [round(float(corners[j][0]), 2), round(float(corners[j][1]), 2), round(float(corners[j][2]), 2)]]
        for i, j in idx_pairs
    ]


def _flatten_xyz_round(arr: np.ndarray, decimals: int = 2) -> list[float]:
    return [round(float(v), decimals) for v in arr.reshape(-1)]


def _build_pocket_template_and_indices(
    rec_top,
    rec_pos_A: np.ndarray,
    pocket_vis_rids: set[int],
) -> tuple[str, np.ndarray, list[dict[str, Any]]]:
    """Build 15 A pocket heavy-atom PDB template and exact matching receptor atom indices + polar metadata."""
    import openmm as mm
    from openmm import app, unit

    rec_atoms = list(rec_top.atoms())
    buf = io.StringIO()
    pos_nm = [mm.Vec3(p[0] / 10.0, p[1] / 10.0, p[2] / 10.0) for p in rec_pos_A] * unit.nanometer
    app.PDBFile.writeFile(rec_top, pos_nm, buf, keepIds=True)

    template_lines: list[str] = []
    vis_indices: list[int] = []
    polar_meta: list[dict[str, Any]] = []
    cursor = 0

    for ln in buf.getvalue().splitlines():
        if ln.startswith(("ATOM  ", "HETATM")):
            atom = rec_atoms[cursor]
            cursor += 1
            elem = (ln[76:78].strip() or ln[12:16].strip()[0]).upper()
            rid = int(atom.residue.id)
            if elem != "H" and rid in pocket_vis_rids:
                template_lines.append(ln)
                vis_indices.append(atom.index)
                if elem in ("N", "O"):
                    res_lbl = f"{atom.residue.name.strip().capitalize()}{rid}"
                    polar_meta.append({
                        "atom_idx": atom.index,
                        "res_label": res_lbl,
                        "atom_name": atom.name.strip(),
                        "is_anchor": rid in VFT_ANCHOR_RIDS,
                    })

    template_pdb = "\n".join(template_lines) + "\nTER\nEND\n"
    return template_pdb, np.asarray(vis_indices, dtype=int), polar_meta


def _extract_explicit_water_frame(
    frame_idx: int,
    time_ps: float,
    pos_A: np.ndarray,
    box_A: np.ndarray,
    n_rec: int,
    n_lig: int,
    pocket_vis_idx: np.ndarray,
    pocket_polar_meta: list[dict[str, Any]],
    lig_heavy_local: list[int],
    lig_polar_meta: list[dict[str, Any]],
    water_triples: np.ndarray,
    water_resids: np.ndarray,
    trp_anchor_ctr: np.ndarray,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Extract compact single MD frame: pocket xyz, ligand xyz, 8 A explicit TIP3P shell, H-bonds & water bridges."""
    lig_xyz = pos_A[n_rec : n_rec + n_lig]
    lig_heavy_xyz = pos_A[[n_rec + i for i in lig_heavy_local]]
    lig_ctr = lig_heavy_xyz.mean(axis=0)

    # Wrap all TIP3P water oxygens via exact Wigner-Seitz MIC around ligand center; translate H1/H2 rigidly!
    w_o_raw = pos_A[water_triples[:, 0]]
    w_h1_raw = pos_A[water_triples[:, 1]]
    w_h2_raw = pos_A[water_triples[:, 2]]
    w_o_ws = _wrap_wigner_seitz(w_o_raw, lig_ctr, box_A)
    w_shift = w_o_ws - w_o_raw
    w_h1_ws = w_h1_raw + w_shift
    w_h2_ws = w_h2_raw + w_shift

    # Pre-filter candidate waters around ligand or canonical VFT anchor cleft
    d_ctr = np.linalg.norm(w_o_ws - lig_ctr, axis=1)
    d_anc = np.linalg.norm(w_o_ws - trp_anchor_ctr, axis=1)
    cand_mask = (d_ctr <= 14.5) | (d_anc <= 7.0)
    cand_idx = np.nonzero(cand_mask)[0]

    rec_polar_idx = np.asarray([m["atom_idx"] for m in pocket_polar_meta], dtype=int)
    rec_polar_xyz = pos_A[rec_polar_idx] if len(rec_polar_idx) else np.zeros((0, 3), dtype=float)
    lig_polar_xyz = np.asarray([pos_A[n_rec + m["local_idx"]] for m in lig_polar_meta], dtype=float) if lig_polar_meta else np.zeros((0, 3), dtype=float)

    # 1. Direct Ligand <-> Receptor H-bonds / salt bridges (<= 3.5 A)
    direct_hbonds: list[dict[str, Any]] = []
    if len(lig_polar_xyz) and len(rec_polar_xyz):
        d_lr = np.linalg.norm(lig_polar_xyz[:, None, :] - rec_polar_xyz[None, :, :], axis=2)
        li_arr, rj_arr = np.nonzero(d_lr <= HBOND_CUTOFF_A)
        raw_hb = []
        for li, rj in zip(li_arr, rj_arr):
            dist = float(d_lr[li, rj])
            p1 = lig_polar_xyz[li]
            p2 = rec_polar_xyz[rj]
            rm = pocket_polar_meta[int(rj)]
            lm = lig_polar_meta[int(li)]
            raw_hb.append({
                "p1": [round(float(p1[0]), 2), round(float(p1[1]), 2), round(float(p1[2]), 2)],
                "p2": [round(float(p2[0]), 2), round(float(p2[1]), 2), round(float(p2[2]), 2)],
                "dist": round(dist, 2),
                "rec_res": rm["res_label"],
                "rec_atom": rm["atom_name"],
                "lig_atom": lm["atom_name"],
                "is_anchor": bool(rm["is_anchor"]),
            })
        raw_hb.sort(key=lambda x: (not x["is_anchor"], x["dist"]))
        direct_hbonds = raw_hb[:24]

    # 2. Shell waters (<= 8.0 A from ligand heavy atoms OR <= 6.0 A from canonical anchor cleft) + Water Bridges
    waters_out: list[list[Any]] = []
    water_bridges: list[dict[str, Any]] = []
    n_bridge_waters = 0
    n_first_shell = 0

    if len(cand_idx):
        cand_o = w_o_ws[cand_idx]
        d_wl_heavy = np.min(np.linalg.norm(cand_o[:, None, :] - lig_heavy_xyz[None, :, :], axis=2), axis=1)
        d_w_anc = np.linalg.norm(cand_o - trp_anchor_ctr, axis=1)
        keep_local = np.nonzero((d_wl_heavy <= WATER_SHELL_CUTOFF_A) | (d_w_anc <= 6.0))[0]

        if len(keep_local):
            keep_o = cand_o[keep_local]
            keep_d_heavy = d_wl_heavy[keep_local]
            d_w_lpol = (
                np.linalg.norm(keep_o[:, None, :] - lig_polar_xyz[None, :, :], axis=2)
                if len(lig_polar_xyz)
                else np.full((len(keep_local), 0), 99.0)
            )
            d_w_rpol = (
                np.linalg.norm(keep_o[:, None, :] - rec_polar_xyz[None, :, :], axis=2)
                if len(rec_polar_xyz)
                else np.full((len(keep_local), 0), 99.0)
            )

            for k_i, loc_i in enumerate(keep_local):
                gi = int(cand_idx[loc_i])
                d_lh = float(keep_d_heavy[k_i])
                tier = 0
                if d_lh <= WATER_FIRST_SHELL_A:
                    tier = 1
                    n_first_shell += 1

                # Check ligand-water-receptor water bridge (both legs <= 3.5 A)
                is_bridge = False
                if d_w_lpol.shape[1] and d_w_rpol.shape[1]:
                    l_hits = np.nonzero(d_w_lpol[k_i] <= HBOND_CUTOFF_A)[0]
                    r_hits = np.nonzero(d_w_rpol[k_i] <= HBOND_CUTOFF_A)[0]
                    if len(l_hits) and len(r_hits):
                        is_bridge = True
                        tier = 2
                        n_bridge_waters += 1
                        best_li = int(l_hits[np.argmin(d_w_lpol[k_i, l_hits])])
                        d_lw = float(d_w_lpol[k_i, best_li])
                        lp = lig_polar_xyz[best_li]
                        wp = keep_o[k_i]
                        lm = lig_polar_meta[best_li]

                        # Up to 2 distinct receptor residues per bridging water (anchor residues first)
                        r_sorted = sorted(
                            [int(rj) for rj in r_hits],
                            key=lambda rj: (not pocket_polar_meta[rj]["is_anchor"], float(d_w_rpol[k_i, rj])),
                        )
                        seen_res: set[str] = set()
                        for rj in r_sorted:
                            rm = pocket_polar_meta[rj]
                            if rm["res_label"] in seen_res:
                                continue
                            seen_res.add(rm["res_label"])
                            rp = rec_polar_xyz[rj]
                            water_bridges.append({
                                "lig_p": [round(float(lp[0]), 2), round(float(lp[1]), 2), round(float(lp[2]), 2)],
                                "wat_p": [round(float(wp[0]), 2), round(float(wp[1]), 2), round(float(wp[2]), 2)],
                                "rec_p": [round(float(rp[0]), 2), round(float(rp[1]), 2), round(float(rp[2]), 2)],
                                "d_lw": round(d_lw, 2),
                                "d_wr": round(float(d_w_rpol[k_i, rj]), 2),
                                "rec_res": rm["res_label"],
                                "rec_atom": rm["atom_name"],
                                "lig_atom": lm["atom_name"],
                                "wat_id": int(water_resids[gi]),
                                "is_anchor": bool(rm["is_anchor"]),
                            })
                            if len(seen_res) >= 2:
                                break

                o_p = w_o_ws[gi]
                h1_p = w_h1_ws[gi]
                h2_p = w_h2_ws[gi]
                waters_out.append([
                    round(float(o_p[0]), 2), round(float(o_p[1]), 2), round(float(o_p[2]), 2),
                    round(float(h1_p[0]), 2), round(float(h1_p[1]), 2), round(float(h1_p[2]), 2),
                    round(float(h2_p[0]), 2), round(float(h2_p[1]), 2), round(float(h2_p[2]), 2),
                    int(tier),
                    int(water_resids[gi]),
                ])

    frame_metrics = {
        **metrics,
        "waters_35A": int(n_first_shell),
        "bridge_waters": int(n_bridge_waters),
        "shell_waters_8A": int(len(waters_out)),
        "direct_hbonds": int(len(direct_hbonds)),
    }
    return {
        "frame_idx": int(frame_idx),
        "time_ps": round(float(time_ps), 1),
        "pocket_xyz": _flatten_xyz_round(pos_A[pocket_vis_idx], 2),
        "ligand_xyz": _flatten_xyz_round(lig_xyz, 2),
        "waters": waters_out,
        "direct_hbonds": direct_hbonds,
        "water_bridges": water_bridges,
        "metrics": frame_metrics,
    }


def _extract_solvent_box_payload(
    pos_A: np.ndarray,
    box_A: np.ndarray,
    n_rec: int,
    n_lig: int,
    lig_heavy_local: list[int],
    water_triples: np.ndarray,
    ion_records: list[tuple[int, str]],
    seed: int = 20261213,
) -> dict[str, Any]:
    """Extract compact full-dodecahedron solvent box + 100% Na+/Cl- ions + representative bulk TIP3P cloud."""
    rec_ctr = pos_A[:n_rec].mean(axis=0)
    lig_ctr = pos_A[[n_rec + i for i in lig_heavy_local]].mean(axis=0)

    w_o_ws = _wrap_wigner_seitz(pos_A[water_triples[:, 0]], rec_ctr, box_A)
    n_waters_total = int(len(w_o_ws))

    # Exclude pocket-shell waters around ligand (already rendered as full all-atom H-O-H sticks)
    d_lig = np.linalg.norm(w_o_ws - lig_ctr, axis=1)
    bulk_o = w_o_ws[d_lig > WATER_SHELL_CUTOFF_A]
    if len(bulk_o) > MAX_BULK_WATERS_VIS:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(bulk_o), size=MAX_BULK_WATERS_VIS, replace=False))
        bulk_vis = bulk_o[pick]
    else:
        bulk_vis = bulk_o

    ions_out: list[list[Any]] = []
    n_na, n_cl = 0, 0
    if ion_records:
        ion_idx = np.asarray([idx for idx, _ in ion_records], dtype=int)
        ion_ws = _wrap_wigner_seitz(pos_A[ion_idx], rec_ctr, box_A)
        for (_, sym), xyz in zip(ion_records, ion_ws):
            code = "NA" if sym.upper() == "NA" else "CL"
            if code == "NA":
                n_na += 1
            else:
                n_cl += 1
            ions_out.append([round(float(xyz[0]), 2), round(float(xyz[1]), 2), round(float(xyz[2]), 2), code])

    return {
        "box_shape": "dodecahedron",
        "box_vectors_A": [[round(float(v), 2) for v in row] for row in box_A],
        "box_center_A": [round(float(v), 2) for v in rec_ctr],
        "polyhedron_edges": _voronoi_box_edges(box_A, rec_ctr),
        "n_waters_total": n_waters_total,
        "n_waters_shown": int(len(bulk_vis)),
        "n_na": n_na,
        "n_cl": n_cl,
        "n_atoms_total": int(len(pos_A)),
        "ions": ions_out,
        "bulk_waters_o": _flatten_xyz_round(bulk_vis, 1),
    }


def save_water_cache(cliff_tag: str, explicit_water: dict[str, Any], md_pocket_pdb: str, md_lig_sdf: str) -> Path:
    """Persist gzip-compressed explicit-water MD trajectory cache for cloud/local instant viewing."""
    MD_WATER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MD_WATER_CACHE_DIR / f"{cliff_tag}.json.gz"
    bundle = {
        "cliff_tag": cliff_tag,
        "md_pocket_pdb": md_pocket_pdb,
        "md_lig_sdf": md_lig_sdf,
        "explicit_water": explicit_water,
    }
    raw = json.dumps(bundle, separators=(",", ":")).encode("utf-8")
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(raw)
    return out_path


def load_water_cache(cliff_tag: str) -> dict[str, Any] | None:
    path = MD_WATER_CACHE_DIR / f"{cliff_tag}.json.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def _get_stage_b_receptor_cache() -> dict[str, Any]:
    """Prepare and cache 5K5S Chain A VFT receptor topology/positions & pocket indices once per process."""
    global _STAGE_B_REC_CACHE
    if _STAGE_B_REC_CACHE is not None:
        return _STAGE_B_REC_CACHE

    from openmm import unit
    from pdbfixer import PDBFixer

    fixer = PDBFixer(pdbfile=io.StringIO((DATA_3D_DIR / "5K5S_chainA_vft.pdb").read_text(encoding="utf-8")))
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    rec_top, rec_pos = fixer.topology, fixer.positions

    trp_ref = _load_trp_ref("5K5S")
    trp_anchor_ctr = np.mean([trp_ref["N"], trp_ref["CA"], trp_ref["COOH"]], axis=0)
    rec_pos_A0 = np.array([[p.x * 10.0, p.y * 10.0, p.z * 10.0] for p in rec_pos.value_in_unit(unit.nanometer)], dtype=float)
    trp_pts = np.array([v for k, v in trp_ref.items() if k != "COOH"], dtype=float)
    pocket_rids = set()
    pocket_vis_rids = set()
    for atom in rec_top.atoms():
        if atom.element is not None and atom.element.atomic_number > 1:
            d_trp = float(np.min(np.linalg.norm(trp_pts - rec_pos_A0[atom.index], axis=1)))
            if d_trp <= 5.5:
                pocket_rids.add(int(atom.residue.id))
            if d_trp <= 15.0:
                pocket_vis_rids.add(int(atom.residue.id))

    pocket_template_pdb, pocket_vis_idx, pocket_polar_meta = _build_pocket_template_and_indices(
        rec_top, rec_pos_A0, pocket_vis_rids
    )

    rec_cooh_idx, rec_nh3_idx, lb1_ca_idx, lb2_ca_idx, pocket_heavy_idx = [], [], [], [], []
    for atom in rec_top.atoms():
        rid = int(atom.residue.id)
        if (rid, atom.name) in VFT_COOH_ANCHOR:
            rec_cooh_idx.append(atom.index)
        if (rid, atom.name) in VFT_NH3_ANCHOR:
            rec_nh3_idx.append(atom.index)
        if atom.name == "CA" and rid in VFT_LB1_CA_RIDS:
            lb1_ca_idx.append(atom.index)
        if atom.name == "CA" and rid in VFT_LB2_CA_RIDS:
            lb2_ca_idx.append(atom.index)
        if rid in pocket_rids and atom.element is not None and atom.element.atomic_number > 1:
            pocket_heavy_idx.append(atom.index)

    _STAGE_B_REC_CACHE = {
        "rec_top": rec_top,
        "rec_pos": rec_pos,
        "trp_ref": trp_ref,
        "trp_anchor_ctr": trp_anchor_ctr,
        "pocket_vis_rids": pocket_vis_rids,
        "pocket_template_pdb": pocket_template_pdb,
        "pocket_vis_idx": pocket_vis_idx,
        "pocket_polar_meta": pocket_polar_meta,
        "rec_cooh_idx": rec_cooh_idx,
        "rec_nh3_idx": rec_nh3_idx,
        "lb1_ca_idx": lb1_ca_idx,
        "lb2_ca_idx": lb2_ca_idx,
        "pocket_heavy_idx": pocket_heavy_idx,
        "pocket_ref_A": rec_pos_A0[pocket_heavy_idx],
        "lobe_dist_ref_A": float(np.linalg.norm(rec_pos_A0[lb1_ca_idx].mean(axis=0) - rec_pos_A0[lb2_ca_idx].mean(axis=0))),
    }
    return _STAGE_B_REC_CACHE


def run_stage_b_gpu_md(
    stage_a_res: dict[str, Any],
    progress_cb: Callable[[int, str], None] | None = None,
    seed: int = 20261213,
) -> dict[str, Any]:
    """Run P1.5 Stage B GPU explicit-water TIP3P MD + 4-component OBC2 MM-GBSA on a Stage A result."""
    caps = detect_capabilities()
    if not caps["stage_b_gpu_md"]:
        raise RuntimeError(caps["md_status_note"])
    if not stage_a_res.get("anchor_found") or not stage_a_res.get("ligand_sdf"):
        raise ValueError("Cannot run Stage B MD without a valid Stage A anchored ligand pose.")

    def _prog(pct: int, msg: str):
        if progress_cb:
            progress_cb(pct, msg)

    with _GPU_LOCK:
        import openmm as mm
        from openmm import app, unit

        t0 = time.perf_counter()
        KCAL = 1.0 / 4.184
        _prog(15, "Preparing 5K5S VFT receptor (AMBER ff14SB) and OpenFF Sage 2.2.1 + NAGL ligand...")

        rdmol = Chem.MolFromMolBlock(stage_a_res["ligand_sdf"], removeHs=False)
        anchor_type, anchor_info = _find_anchor_atoms(rdmol)
        assert anchor_info is not None
        n_idx, ca_idx, cooh_idxs, _ = anchor_info
        lig_heavy_local = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetAtomicNum() > 1]

        rc = _get_stage_b_receptor_cache()
        rec_top = rc["rec_top"]
        rec_pos = rc["rec_pos"]
        trp_ref = rc["trp_ref"]
        trp_anchor_ctr = rc["trp_anchor_ctr"]
        pocket_vis_rids = rc["pocket_vis_rids"]
        pocket_template_pdb = rc["pocket_template_pdb"]
        pocket_vis_idx = rc["pocket_vis_idx"]
        pocket_polar_meta = rc["pocket_polar_meta"]
        rec_cooh_idx = rc["rec_cooh_idx"]
        rec_nh3_idx = rc["rec_nh3_idx"]
        lb1_ca_idx = rc["lb1_ca_idx"]
        lb2_ca_idx = rc["lb2_ca_idx"]
        pocket_heavy_idx = rc["pocket_heavy_idx"]
        pocket_ref_A = rc["pocket_ref_A"]
        lobe_dist_ref_A = rc["lobe_dist_ref_A"]

        lig_xml, lig_top, lig_pos = _openff_mol_to_openmm_xml(rdmol, "LIG")
        lig_atoms = list(lig_top.atoms())
        lig_polar_meta = [
            {
                "local_idx": i,
                "atom_name": lig_atoms[i].name.strip(),
            }
            for i, a in enumerate(rdmol.GetAtoms())
            if a.GetAtomicNum() in (7, 8, 16)
        ]

        ff_exp = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", io.StringIO(lig_xml))
        ff_vac = app.ForceField("amber14/protein.ff14SB.xml", io.StringIO(lig_xml))

        mod_comp = app.Modeller(rec_top, rec_pos)
        mod_comp.add(lig_top, lig_pos)
        n_rec = rec_top.getNumAtoms()
        n_lig = lig_top.getNumAtoms()
        n_tot = mod_comp.topology.getNumAtoms()

        _prog(28, "Solvating complex in dodecahedron explicit TIP3P water + 0.15 M NaCl...")
        mod_sol = app.Modeller(mod_comp.topology, mod_comp.positions)
        mod_sol.addSolvent(
            ff_exp, model="tip3p", padding=0.7 * unit.nanometer, boxShape="dodecahedron",
            ionicStrength=0.15 * unit.molar, neutralize=True,
        )

        # Index every TIP3P water (O, H1, H2) and every Na+/Cl- ion once
        water_triples_list: list[tuple[int, int, int]] = []
        water_resids_list: list[int] = []
        ion_records: list[tuple[int, str]] = []
        for res in mod_sol.topology.residues():
            if res.name == "HOH":
                o_i = h1_i = h2_i = None
                for a in res.atoms():
                    if a.name == "O":
                        o_i = a.index
                    elif a.name in ("H1", "H"):
                        h1_i = a.index
                    elif a.name == "H2":
                        h2_i = a.index
                    elif a.element is not None and a.element.atomic_number == 1:
                        if h1_i is None:
                            h1_i = a.index
                        elif h2_i is None:
                            h2_i = a.index
                if o_i is not None and h1_i is not None and h2_i is not None:
                    water_triples_list.append((o_i, h1_i, h2_i))
                    try:
                        water_resids_list.append(int(res.id))
                    except Exception:
                        water_resids_list.append(len(water_resids_list) + 1)
            else:
                for a in res.atoms():
                    if a.element is not None and a.element.symbol in ("Na", "Cl"):
                        ion_records.append((a.index, a.element.symbol))

        water_triples = np.asarray(water_triples_list, dtype=int)
        water_resids = np.asarray(water_resids_list, dtype=int)
        water_o_idx = water_triples[:, 0] if len(water_triples) else np.zeros((0,), dtype=int)

        sys_exp = ff_exp.createSystem(
            mod_sol.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * unit.nanometer,
            constraints=app.HBonds, rigidWater=True,
        )

        # PBC-safe harmonic restraints on distant protein CAs (>10 A) & crystal breaks
        pos_re = mm.CustomExternalForce("0.5*k_rec*periodicdistance(x, y, z, x0, y0, z0)^2")
        pos_re.addGlobalParameter("k_rec", 1000.0)
        pos_re.addPerParticleParameter("x0"); pos_re.addPerParticleParameter("y0"); pos_re.addPerParticleParameter("z0")
        ctr_nm = trp_ref["CA"] / 10.0
        break_rids = {20, 119, 135, 359, 393, 530}
        for atom in mod_sol.topology.atoms():
            if atom.index < n_rec and atom.name == "CA":
                rid = int(atom.residue.id)
                p = mod_sol.positions[atom.index].value_in_unit(unit.nanometer)
                if (rid in break_rids) or (np.linalg.norm(np.array([p.x, p.y, p.z]) - ctr_nm) > 1.0):
                    pos_re.addParticle(atom.index, [p.x, p.y, p.z])
        sys_exp.addForce(pos_re)

        lig_re = mm.CustomExternalForce("0.5*k_lig*periodicdistance(x, y, z, x0, y0, z0)^2")
        lig_re.addGlobalParameter("k_lig", 2000.0)
        lig_re.addPerParticleParameter("x0"); lig_re.addPerParticleParameter("y0"); lig_re.addPerParticleParameter("z0")
        for loc_i in sorted({n_idx, ca_idx, *cooh_idxs}):
            gi = n_rec + loc_i
            p = mod_sol.positions[gi].value_in_unit(unit.nanometer)
            lig_re.addParticle(gi, [p.x, p.y, p.z])
        sys_exp.addForce(lig_re)

        gprops = dict(caps["gpu_props"])
        plat_name = gprops.pop("platform")
        plat = mm.Platform.getPlatformByName(plat_name)

        def _eval_4comp(ctx_full, ctx_vdw, pos):
            ctx_full.setPositions(pos)
            ctx_vdw.setPositions(pos)
            e_nb = ctx_full.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
            e_vdw = ctx_vdw.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
            e_elec = e_nb - e_vdw
            e_gb_tot = ctx_full.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
            e_gb_pol = ctx_full.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
            return e_vdw, e_elec, e_gb_pol, e_gb_tot - e_gb_pol

        def _geom_snapshot_metrics(pos_A: np.ndarray, lig_eq_heavy: np.ndarray) -> dict[str, Any]:
            p_n = pos_A[n_rec + n_idx]
            p_ca = pos_A[n_rec + ca_idx]
            p_co = np.mean(pos_A[[n_rec + ci for ci in cooh_idxs]], axis=0)
            nt_rmsd = math.sqrt((np.sum((p_n - trp_ref["N"]) ** 2) + np.sum((p_ca - trp_ref["CA"]) ** 2) + np.sum((p_co - trp_ref["COOH"]) ** 2)) / 3.0)
            lig_cur_heavy = pos_A[[n_rec + i for i in lig_heavy_local]]
            lig_rmsd = float(np.sqrt(np.mean(np.sum((lig_cur_heavy - lig_eq_heavy) ** 2, axis=1))))
            pkt_rmsd = float(np.sqrt(np.mean(np.sum((pos_A[pocket_heavy_idx] - pocket_ref_A) ** 2, axis=1))))
            lobe_cur = float(np.linalg.norm(pos_A[lb1_ca_idx].mean(axis=0) - pos_A[lb2_ca_idx].mean(axis=0)))
            lobe_da = lobe_cur - lobe_dist_ref_A
            co_pts = pos_A[[n_rec + ci for ci in cooh_idxs]]
            ok_co = int(float(np.min(np.linalg.norm(co_pts[:, None, :] - pos_A[rec_cooh_idx][None, :, :], axis=2))) <= 3.5)
            ok_nh = int(float(np.min(np.linalg.norm(pos_A[rec_nh3_idx] - p_n, axis=1))) <= 3.5)
            dual_anc = int(ok_co and ok_nh and nt_rmsd <= 2.0)
            return {
                "nt_rmsd_A": round(nt_rmsd, 3),
                "lig_rmsd_A": round(lig_rmsd, 3),
                "pocket_rmsd_A": round(pkt_rmsd, 3),
                "lobe_open_dA": round(lobe_da, 3),
                "hb_cooh": ok_co,
                "hb_nh3": ok_nh,
                "dual_anchor": dual_anc,
            }

        def _execute_md(safe_1fs: bool = False):
            dt_prod = 0.001 if safe_1fs else 0.002
            n_eq2 = 8000 if safe_1fs else 4000
            n_snap_steps = 2000 if safe_1fs else 1000
            integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 5.0 / unit.picosecond, 0.001 * unit.picosecond)
            integ.setRandomNumberSeed(seed + (1000 if safe_1fs else 0))
            sim = app.Simulation(mod_sol.topology, sys_exp, integ, plat, gprops)
            sim.context.setPositions(mod_sol.positions)

            _prog(38, f"L-BFGS induced-fit minimization on {caps['gpu_name']}...")
            sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=4000 if safe_1fs else 2500)

            _prog(50, "10 ps NVT induced-fit equilibration in explicit TIP3P water (300 K)...")
            sim.context.setVelocitiesToTemperature(50 * unit.kelvin, seed)
            sim.context.setParameter("k_lig", 500.0)
            sim.step(2000)
            integ.setStepSize(dt_prod * unit.picosecond)
            integ.setFriction(2.0 / unit.picosecond)
            sim.step(n_eq2)

            st_eq = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            pos_eq_A = st_eq.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            box_eq_A = st_eq.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            lig_eq_heavy = pos_eq_A[[n_rec + i for i in lig_heavy_local]]

            # Record Frame 0 (0 ps, end of induced-fit equilibration, right as ligand tether releases)
            m0 = _geom_snapshot_metrics(pos_eq_A, lig_eq_heavy)
            traj_frames: list[dict[str, Any]] = [
                _extract_explicit_water_frame(
                    frame_idx=0,
                    time_ps=0.0,
                    pos_A=pos_eq_A,
                    box_A=box_eq_A,
                    n_rec=n_rec,
                    n_lig=n_lig,
                    pocket_vis_idx=pocket_vis_idx,
                    pocket_polar_meta=pocket_polar_meta,
                    lig_heavy_local=lig_heavy_local,
                    lig_polar_meta=lig_polar_meta,
                    water_triples=water_triples,
                    water_resids=water_resids,
                    trp_anchor_ctr=trp_anchor_ctr,
                    metrics={**m0, "dG_mmgbsa": None},
                )
            ]

            sim.context.setParameter("k_lig", 0.0)
            ctx_c_full, ctx_c_vdw = _build_4comp_gbsa_contexts(ff_vac, mod_comp.topology, plat, gprops)
            ctx_r_full, ctx_r_vdw = _build_4comp_gbsa_contexts(app.ForceField("amber14/protein.ff14SB.xml"), rec_top, plat, gprops)
            ctx_l_full, ctx_l_vdw = _build_4comp_gbsa_contexts(ff_vac, lig_top, plat, gprops)

            vdws, elecs, gbs, sasas, tots = [], [], [], [], []
            nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs, hb_coohs, hb_nh3s, dual_ancs, wat_cnts = [], [], [], [], [], [], [], []
            final_pos_A = None
            final_box_A = None
            try:
                for snap in range(12):
                    _prog(56 + int((snap + 1) * 3.2), f"Unrestrained explicit-water MD & MM-GBSA snapshot {snap + 1}/12 ({(snap + 1) * 2} ps)...")
                    sim.step(n_snap_steps)
                    st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
                    pos_nm = st.getPositions(asNumpy=True)
                    pos_A = pos_nm.value_in_unit(unit.angstrom)
                    box_A = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                    final_pos_A = pos_A
                    final_box_A = box_A

                    cv, ce, cg, cs = _eval_4comp(ctx_c_full, ctx_c_vdw, pos_nm[:n_tot])
                    rv, re_, rg, rs = _eval_4comp(ctx_r_full, ctx_r_vdw, pos_nm[:n_rec])
                    lv, le_, lg, ls = _eval_4comp(ctx_l_full, ctx_l_vdw, pos_nm[n_rec:n_tot])
                    dv, de, dg, ds = cv - rv - lv, ce - re_ - le_, cg - rg - lg, cs - rs - ls
                    dg_snap = dv + de + dg + ds
                    vdws.append(dv); elecs.append(de); gbs.append(dg); sasas.append(ds); tots.append(dg_snap)

                    gm = _geom_snapshot_metrics(pos_A, lig_eq_heavy)
                    nt_rmsds.append(gm["nt_rmsd_A"])
                    lig_rmsds.append(gm["lig_rmsd_A"])
                    pkt_rmsds.append(gm["pocket_rmsd_A"])
                    lobe_dAs.append(gm["lobe_open_dA"])
                    hb_coohs.append(gm["hb_cooh"])
                    hb_nh3s.append(gm["hb_nh3"])
                    dual_ancs.append(gm["dual_anchor"])

                    fr = _extract_explicit_water_frame(
                        frame_idx=snap + 1,
                        time_ps=float((snap + 1) * 2),
                        pos_A=pos_A,
                        box_A=box_A,
                        n_rec=n_rec,
                        n_lig=n_lig,
                        pocket_vis_idx=pocket_vis_idx,
                        pocket_polar_meta=pocket_polar_meta,
                        lig_heavy_local=lig_heavy_local,
                        lig_polar_meta=lig_polar_meta,
                        water_triples=water_triples,
                        water_resids=water_resids,
                        trp_anchor_ctr=trp_anchor_ctr,
                        metrics={**gm, "dG_mmgbsa": round(float(dg_snap), 2)},
                    )
                    traj_frames.append(fr)
                    wat_cnts.append(fr["metrics"]["waters_35A"])
            finally:
                del ctx_c_full, ctx_c_vdw, ctx_r_full, ctx_r_vdw, ctx_l_full, ctx_l_vdw, sim
            return (
                vdws, elecs, gbs, sasas, tots,
                nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs,
                hb_coohs, hb_nh3s, dual_ancs, wat_cnts,
                final_pos_A, final_box_A, traj_frames,
            )

        try:
            (
                vdws, elecs, gbs, sasas, tots,
                nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs,
                hb_coohs, hb_nh3s, dual_ancs, wat_cnts,
                final_pos_A, final_box_A, traj_frames,
            ) = _execute_md(False)
        except Exception:
            _prog(35, "Retrying with 4000-step minimization + 1 fs safe integration...")
            (
                vdws, elecs, gbs, sasas, tots,
                nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs,
                hb_coohs, hb_nh3s, dual_ancs, wat_cnts,
                final_pos_A, final_box_A, traj_frames,
            ) = _execute_md(True)

        assert final_pos_A is not None and final_box_A is not None
        _prog(96, "Packing explicit TIP3P water trajectory, water bridges & dodecahedron solvent box...")

        # Extract post-MD ligand SDF & relaxed 15 A pocket PDB
        md_lig = Chem.Mol(rdmol)
        conf_f = md_lig.GetConformer(0)
        for i in range(md_lig.GetNumAtoms()):
            xyz = final_pos_A[n_rec + i]
            conf_f.SetAtomPosition(i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        md_lig_sdf = Chem.MolToMolBlock(md_lig)

        buf = io.StringIO()
        app.PDBFile.writeFile(rec_top, [mm.Vec3(p[0] / 10.0, p[1] / 10.0, p[2] / 10.0) for p in final_pos_A[:n_rec]] * unit.nanometer, buf, keepIds=True)
        md_pocket_lines = []
        for ln in buf.getvalue().splitlines():
            if ln.startswith("ATOM"):
                elem = (ln[76:78].strip() or ln[12:16].strip()[0]).upper()
                if elem != "H" and int(ln[22:26]) in pocket_vis_rids:
                    md_pocket_lines.append(ln)
        md_pocket_pdb = "\n".join(md_pocket_lines) + "\nTER\nEND\n"
        md_complex_pdb = build_complex_pdb(md_pocket_pdb, md_lig_sdf)

        solvent_box = _extract_solvent_box_payload(
            pos_A=final_pos_A,
            box_A=final_box_A,
            n_rec=n_rec,
            n_lig=n_lig,
            lig_heavy_local=lig_heavy_local,
            water_triples=water_triples,
            ion_records=ion_records,
            seed=seed,
        )

        explicit_water_payload = {
            "version": 1,
            "water_model": "TIP3P",
            "ionic_strength_M": 0.15,
            "shell_cutoff_A": WATER_SHELL_CUTOFF_A,
            "first_shell_cutoff_A": WATER_FIRST_SHELL_A,
            "hbond_cutoff_A": HBOND_CUTOFF_A,
            "n_frames": len(traj_frames),
            "pocket_template_pdb": pocket_template_pdb,
            "ligand_template_sdf": md_lig_sdf,
            "frames": traj_frames,
            "solvent_box": solvent_box,
        }

        dG_mmgbsa = round(float(np.mean(tots)), 2)
        ens_strain = float(stage_a_res["stage_a"]["ens_strain_kcal"])
        stage_b_data = {
            "dE_vdw_kcal": round(float(np.mean(vdws)), 2),
            "dE_elec_kcal": round(float(np.mean(elecs)), 2),
            "dG_GB_desolv_kcal": round(float(np.mean(gbs)), 2),
            "dG_SASA_np_kcal": round(float(np.mean(sasas)), 2),
            "dG_polar_net_kcal": round(float(np.mean(elecs) + np.mean(gbs)), 2),
            "dG_MMGBSA_kcal": dG_mmgbsa,
            "dG_MMGBSA_sem": round(float(np.std(tots, ddof=1) / math.sqrt(len(tots))), 2),
            "dG_MMGBSA_plus_strain": round(dG_mmgbsa + ens_strain, 2),
            "md_nt_rmsd_mean": round(float(np.mean(nt_rmsds)), 3),
            "md_nt_rmsd_final": round(float(nt_rmsds[-1]), 3),
            "md_lig_rmsd_mean": round(float(np.mean(lig_rmsds)), 3),
            "md_pocket_rmsd_A": round(float(np.mean(pkt_rmsds)), 3),
            "md_lobe_open_dA": round(float(np.mean(lobe_dAs)), 3),
            "md_hb_cooh_occ": round(float(np.mean(hb_coohs)), 3),
            "md_hb_nh3_occ": round(float(np.mean(hb_nh3s)), 3),
            "md_dual_anchor_occ": round(float(np.mean(dual_ancs)), 3),
            "md_pocket_waters_35A": round(float(np.mean(wat_cnts)), 2),
            "gpu_name": caps["gpu_name"],
            "elapsed_md_s": round(time.perf_counter() - t0, 1),
        }

        verdict = evaluate_four_lights(
            stage_a_res["stage_a"]["ens_cb_cos"],
            stage_a_res["stage_a"]["ens_strain_kcal"],
            stage_b_data["md_pocket_rmsd_A"],
            stage_b_data["md_nt_rmsd_final"],
            anchor_type=stage_a_res["anchor_type"],
        )
        _prog(100, "Stage B GPU explicit-water MD & 4-component MM-GBSA complete.")
        return {
            **stage_a_res,
            "source": "live_stage_b_md",
            "verdict": verdict,
            "stage_b": stage_b_data,
            "ligand_sdf": md_lig_sdf,
            "receptor_pocket_pdb": md_pocket_pdb,
            "complex_pdb": md_complex_pdb,
            "explicit_water": explicit_water_payload,
            "elapsed_s": round(float(stage_a_res["elapsed_s"]) + stage_b_data["elapsed_md_s"], 1),
        }


# ==================== PRECOMPUTED P1 (114) & P1.5 (28) BENCHMARK LIBRARY ====================

class Structure3DLibrary:
    def __init__(self) -> None:
        self.pocket_pdb_5k5s = (DATA_3D_DIR / "5K5S_vft_pocket.pdb").read_text(encoding="utf-8")
        self.native_trp_5k5s = (DATA_3D_DIR / "native_5K5S_TRP.pdb").read_text(encoding="utf-8")
        vft_full_path = DATA_3D_DIR / "5K5S_chainA_vft.pdb"
        self.full_vft_pdb_5k5s = vft_full_path.read_text(encoding="utf-8") if vft_full_path.is_file() else self.pocket_pdb_5k5s
        self.p1_rows: list[dict[str, Any]] = []
        self.p15_rows: list[dict[str, Any]] = []
        self.p15_by_tag: dict[str, dict[str, Any]] = {}
        self.p15_by_smiles: dict[str, dict[str, Any]] = {}
        self.p15_by_sid: dict[str, dict[str, Any]] = {}
        self.md30_rows: list[dict[str, Any]] = []
        self.md30_by_tag: dict[str, dict[str, Any]] = {}
        self.md30_by_sid: dict[str, dict[str, Any]] = {}
        self.md30_by_smiles: dict[str, dict[str, Any]] = {}
        self.oof_by_sid: dict[str, float] = {}
        self.report: dict[str, Any] = {}
        self.md30_report: dict[str, Any] = {}
        self._water_cache_mem: dict[str, dict[str, Any]] = {}
        self._load()

    def available_water_tags(self) -> set[str]:
        if not MD_WATER_CACHE_DIR.is_dir():
            return set()
        return {p.name[:-8] for p in MD_WATER_CACHE_DIR.glob("*.json.gz")}

    def _get_cached_water_bundle(self, cliff_tag: str) -> dict[str, Any] | None:
        if cliff_tag in self._water_cache_mem:
            return self._water_cache_mem[cliff_tag]
        bundle = load_water_cache(cliff_tag)
        if bundle is not None:
            self._water_cache_mem[cliff_tag] = bundle
        return bundle

    def get_reference_md30(self, ref_spec: str = "auto", residue_len: int | None = None) -> tuple[str | None, dict[str, Any] | None]:
        """Resolve a parent reference peptide (auto: g-EV for len<=2 else g-EVG, or custom sample_id/cliff_tag)."""
        spec = (ref_spec or "auto").strip()
        if spec.lower() in ("none", "off", ""):
            return None, None
        if spec.lower() == "auto":
            ref_name = "g-EV" if (residue_len is not None and residue_len <= 2) else "g-EVG"
        else:
            ref_name = spec
        rec = self.md30_by_sid.get(ref_name) or self.md30_by_tag.get(ref_name)
        if rec is None:
            low = ref_name.lower()
            for sid, r in self.md30_by_sid.items():
                if sid.lower() == low:
                    rec = r
                    ref_name = sid
                    break
        return (ref_name, rec["md30"]) if rec else (ref_name, None)

    def _load(self) -> None:
        p1_path = DATA_3D_DIR / "p1_docking_library.csv"
        if p1_path.is_file():
            with p1_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    self.p1_rows.append({
                        "sample_id": r["sample_id"],
                        "residues": r["residues"],
                        "casr_y": int(r["casr_y"]),
                        "series": r["series"],
                        "residue_len": int(r["residue_len"]),
                        "n_heavy": int(r["n_heavy"]),
                        "vft_5k5s_vina": round(float(r["d3_5k5s_vina_best"]), 2),
                        "vft_7m3g_vina": round(float(r["d3_7m3g_vina_best"]), 2),
                        "tm7_h43_vina": round(float(r["d3_7tm_h43_vina_best"]), 2),
                        "vft_minus_7tm": round(float(r["d3_vft_minus_7tm_ddg"]), 2),
                        "top1_nt_rmsd": round(float(r["d3_vft_nt_rmsd_top1"]), 2),
                        "min_nt_rmsd": round(float(r["d3_vft_nt_rmsd_min"]), 2),
                    })

        # Map neutral canonical SMILES from casr_clean.csv & Track A OOF probabilities
        sid_to_smi: dict[str, str] = {}
        sid_to_len: dict[str, int] = {}
        casr_path = ROOT / "data" / "casr_clean.csv"
        if casr_path.is_file():
            with casr_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    smi_raw = r.get("isomeric_smiles") or r.get("smiles") or ""
                    m = Chem.MolFromSmiles(smi_raw)
                    if m is not None:
                        sid_to_smi[r["sample_id"]] = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
                    rlen = _to_float(r.get("residue_len"))
                    if rlen is not None:
                        sid_to_len[r["sample_id"]] = int(rlen)

        oof_path = ROOT / "data" / "casr_oof_predictions.csv"
        if oof_path.is_file():
            with oof_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    pv = _to_float(r.get("oof_prob_best"))
                    if pv is not None:
                        self.oof_by_sid[r["sample_id"]] = round(pv, 4)

        # Load 30 ns x 3 master benchmark table (84 trajectories across all 28 P1.5 cliff peptides)
        raw_md30_by_tag: dict[str, dict[str, Any]] = {}
        raw_md30_by_sid: dict[str, dict[str, Any]] = {}
        md30_path = DATA_3D_DIR / "all28_30ns_x3_master_table.csv"
        if md30_path.is_file():
            with md30_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    md_norm = normalize_md30_dict(r)
                    if md_norm is None:
                        continue
                    tag = r["cliff_tag"].strip()
                    sid = r["sample_id"].strip()
                    raw_md30_by_tag[tag] = {"row": r, "md30": md_norm}
                    raw_md30_by_sid[sid] = {"row": r, "md30": md_norm}

        water_tags = self.available_water_tags()
        p15_path = DATA_3D_DIR / "p15_cliff_library.csv"
        if p15_path.is_file():
            with p15_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    tag = r["cliff_tag"]
                    sid = r["sample_id"]
                    smi = sid_to_smi.get(sid, "")
                    anc_cb = float(r["anc_cb_cos"])
                    anc_st = float(r["anc_strain_kcal"])
                    pkt_r = float(r["md_pocket_rmsd_A"])
                    nt_f = float(r["md_nt_rmsd_final"])
                    is_alpha = sid.startswith("a-") or sid.startswith("α-")
                    anchor_type = "alpha_peptide" if is_alpha else "gamma_zwitterion"
                    oof_p = self.oof_by_sid.get(sid)

                    md30_entry = raw_md30_by_tag.get(tag) or raw_md30_by_sid.get(sid)
                    md30_dict = md30_entry["md30"] if md30_entry else None
                    res_len = sid_to_len.get(sid)
                    if res_len is None:
                        res_clean = re.sub(r"\[[^\]]+\]", "X", r["residues"])
                        res_len = len(res_clean)
                    pair_delta = None
                    if md30_dict is not None:
                        ref_name = "g-EV" if res_len <= 2 else "g-EVG"
                        ref_ent = raw_md30_by_sid.get(ref_name)
                        pair_delta = evaluate_matched_pair_delta(
                            md30_dict,
                            ref_md30_raw=ref_ent["md30"] if ref_ent else None,
                            ref_name=ref_name,
                            cand_name=sid,
                        )

                    verdict = evaluate_four_lights(
                        anc_cb,
                        anc_st,
                        pkt_r,
                        nt_f,
                        anchor_type=anchor_type,
                        md30=md30_dict,
                        pair_delta=pair_delta,
                        track_a_prob=oof_p,
                    )
                    rec = {
                        "cliff_tag": tag,
                        "sample_id": sid,
                        "residues": r["residues"],
                        "residue_len": res_len,
                        "smiles": smi,
                        "cliff_family": r["cliff_family"],
                        "cohort_role": r["cohort_role"],
                        "casr_y": int(r["casr_y"]),
                        "oof_prob_2d": oof_p,
                        "n_heavy": int(r["n_heavy"]),
                        "anchor_type": anchor_type,
                        "anc_cb_cos": round(anc_cb, 3),
                        "anc_strain_kcal": round(anc_st, 2),
                        "anc_vina": round(float(r["anc_vina"]), 2),
                        "anc_retained": round(float(r["anc_retained"]), 2),
                        "dE_vdw_kcal": round(float(r["dE_vdw_kcal"]), 2),
                        "dE_elec_kcal": round(float(r["dE_elec_kcal"]), 2),
                        "dG_GB_desolv_kcal": round(float(r["dG_GB_desolv_kcal"]), 2),
                        "dG_SASA_np_kcal": round(float(r["dG_SASA_np_kcal"]), 2),
                        "dG_polar_net_kcal": round(float(r["dG_polar_net_kcal"]), 2),
                        "dG_MMGBSA_kcal": round(float(r["dG_MMGBSA_kcal"]), 2),
                        "dG_MMGBSA_sem": round(float(r["dG_MMGBSA_sem"]), 2),
                        "dG_MMGBSA_plus_strain": round(float(r["dG_MMGBSA_kcal"]) + anc_st, 2),
                        "md_nt_rmsd_mean": round(float(r["md_nt_rmsd_mean"]), 3),
                        "md_nt_rmsd_final": round(nt_f, 3),
                        "md_pocket_rmsd_A": round(pkt_r, 3),
                        "md_lobe_open_dA": round(float(r["md_lobe_open_dA"]), 3),
                        "md_dual_anchor_occ": round(float(r["md_dual_anchor_occ"]), 2),
                        "md_pocket_waters_35A": round(float(r["md_pocket_waters_35A"]), 2),
                        "has_water_cache": tag in water_tags,
                        "has_md30": md30_dict is not None,
                        "md30": md30_dict,
                        "pair_delta": pair_delta,
                        "comp2": verdict["comp2"],
                        "comp3": verdict["comp3"],
                        "comp30_full": verdict["comp30_full"],
                        "verdict": verdict,
                    }
                    self.p15_rows.append(rec)
                    self.p15_by_tag[tag] = rec
                    self.p15_by_sid[sid] = rec
                    if smi:
                        self.p15_by_smiles[smi] = rec
                    if md30_dict is not None:
                        md30_row = {
                            "cliff_tag": tag,
                            "sample_id": sid,
                            "residues": r["residues"],
                            "residue_len": res_len,
                            "cliff_family": r["cliff_family"],
                            "cohort_role": r["cohort_role"],
                            "casr_y": int(r["casr_y"]),
                            "oof_prob_2d": oof_p,
                            "anchor_type": anchor_type,
                            "has_water_cache": tag in water_tags,
                            "comp2": verdict["comp2"],
                            "comp3": verdict["comp3"],
                            "comp30_full": verdict["comp30_full"],
                            "comp30_pure": verdict["comp30_pure"],
                            "md30": md30_dict,
                            "pair_delta": pair_delta,
                            "verdict": verdict,
                        }
                        self.md30_rows.append(md30_row)
                        self.md30_by_tag[tag] = md30_row
                        self.md30_by_sid[sid] = md30_row
                        if smi:
                            self.md30_by_smiles[smi] = md30_row

        rep_path = DATA_3D_DIR / "p15_mechanistic_report.json"
        if rep_path.is_file():
            self.report = json.loads(rep_path.read_text(encoding="utf-8"))
        md30_rep_path = DATA_3D_DIR / "all28_30ns_x3_evaluation.json"
        if md30_rep_path.is_file():
            self.md30_report = json.loads(md30_rep_path.read_text(encoding="utf-8"))

    def build_precomputed_result(self, rec: dict[str, Any]) -> dict[str, Any]:
        tag = rec["cliff_tag"]
        bundle = self._get_cached_water_bundle(tag)
        if bundle is not None:
            pocket_pdb = bundle.get("md_pocket_pdb") or self.pocket_pdb_5k5s
            lig_sdf = bundle.get("md_lig_sdf")
            explicit_water = bundle.get("explicit_water")
            rec["has_water_cache"] = True
        else:
            pocket_pdb = self.pocket_pdb_5k5s
            sdf_path = CLIFF_POSES_DIR / f"5K5S_VFT_TRP_{tag}.sdf"
            lig_sdf = sdf_path.read_text(encoding="utf-8") if sdf_path.is_file() else None
            explicit_water = None

        comp_pdb = build_complex_pdb(pocket_pdb, lig_sdf) if lig_sdf else None
        return {
            "source": "precomputed_p15_library",
            "cliff_tag": tag,
            "label": f"{rec['sample_id']} ({rec['residues']})",
            "sample_id": rec["sample_id"],
            "cohort_role": rec["cohort_role"],
            "cliff_family": rec["cliff_family"],
            "casr_y": rec["casr_y"],
            "oof_prob_2d": rec.get("oof_prob_2d"),
            "smiles": rec["smiles"],
            "n_heavy": rec["n_heavy"],
            "anchor_found": True,
            "anchor_type": rec["anchor_type"],
            "verdict": rec["verdict"],
            "stage_a": {
                "ens_cb_cos": rec["anc_cb_cos"],
                "ens_strain_kcal": rec["anc_strain_kcal"],
                "ens_clash_pen": None,
                "ens_local_vina": rec["anc_vina"],
                "anc_retained": rec["anc_retained"],
            },
            "stage_b": {
                "dE_vdw_kcal": rec["dE_vdw_kcal"],
                "dE_elec_kcal": rec["dE_elec_kcal"],
                "dG_GB_desolv_kcal": rec["dG_GB_desolv_kcal"],
                "dG_SASA_np_kcal": rec["dG_SASA_np_kcal"],
                "dG_polar_net_kcal": rec["dG_polar_net_kcal"],
                "dG_MMGBSA_kcal": rec["dG_MMGBSA_kcal"],
                "dG_MMGBSA_sem": rec["dG_MMGBSA_sem"],
                "dG_MMGBSA_plus_strain": rec["dG_MMGBSA_plus_strain"],
                "md_nt_rmsd_mean": rec["md_nt_rmsd_mean"],
                "md_nt_rmsd_final": rec["md_nt_rmsd_final"],
                "md_pocket_rmsd_A": rec["md_pocket_rmsd_A"],
                "md_lobe_open_dA": rec["md_lobe_open_dA"],
                "md_dual_anchor_occ": rec["md_dual_anchor_occ"],
                "md_pocket_waters_35A": rec["md_pocket_waters_35A"],
                "gpu_name": "NVIDIA GeForce GTX 1660 Ti (Precomputed P1.5 Benchmark)",
            },
            "md30": rec.get("md30"),
            "pair_delta": rec.get("pair_delta"),
            "ligand_sdf": lig_sdf,
            "receptor_pocket_pdb": pocket_pdb,
            "native_trp_pdb": self.native_trp_5k5s,
            "complex_pdb": comp_pdb,
            "explicit_water": explicit_water,
            "elapsed_s": 0.0,
        }

    def lookup_by_smiles(self, smiles: str) -> dict[str, Any] | None:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return None
        can = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)
        rec = self.p15_by_smiles.get(can)
        return self.build_precomputed_result(rec) if rec else None


def get_3d_library() -> Structure3DLibrary:
    global _LIB_SINGLETON
    if _LIB_SINGLETON is None:
        _LIB_SINGLETON = Structure3DLibrary()
    return _LIB_SINGLETON


# ==================== 30 ns x 3 MD RESULT INGESTION & OPT-IN RUNNER / BUNDLE EXPORTER ====================

def _aggregate_rep_summaries(tag: str, reps: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multiple replicate summary.json dicts from run_colab_long_md.py into normalized md30 record."""
    def _ms(key: str, ndigits: int = 3) -> tuple[float | None, float | None]:
        vals = [_to_float(x.get(key)) for x in reps]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None, None
        m = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return round(m, ndigits), round(sd, ndigits)

    def _mean_only(key: str, ndigits: int = 3) -> float | None:
        vals = [_to_float(x.get(key)) for x in reps]
        vals = [v for v in vals if v is not None]
        return round(float(np.mean(vals)), ndigits) if vals else None

    first = reps[0]
    bb_m, bb_s = _ms("bb_rmsd_mean_A", 3)
    pk_m, pk_s = _ms("pocket_rmsd_mean_A", 3)
    nt_m, nt_s = _ms("nt_rmsd_mean_A", 3)
    lobe_m, _ = _ms("lobe_open_mean_dA", 3)
    occ_m, occ_s = _ms("dual_anchor_occ", 3)
    dg_m, dg_s = _ms("dG_MMGBSA_mean_kcal", 2)
    dgs_m, dgs_s = _ms("dG_plus_strain_kcal", 2)

    anc_cb = _to_float(first.get("anc_cb_cos"))
    anc_st = _to_float(first.get("anc_strain_kcal"))
    if dgs_m is None and dg_m is not None and anc_st is not None:
        dgs_m = round(dg_m + anc_st, 2)
        dgs_s = dg_s

    rec = {
        "cliff_tag": first.get("cliff_tag") or tag,
        "sample_id": first.get("sample_id") or tag,
        "residues": first.get("residues") or "",
        "cliff_family": first.get("cliff_family") or first.get("role") or "",
        "cohort_role": first.get("cohort_role") or first.get("role") or "",
        "casr_y": int(_to_float(first.get("casr_y"))) if _to_float(first.get("casr_y")) is not None else None,
        "n_reps": len(reps),
        "anc_cb_cos": anc_cb,
        "anc_strain_kcal": anc_st,
        "md30_bb_rmsd_mean_A": bb_m,
        "md30_bb_rmsd_rep_sd_A": bb_s,
        "md30_pocket_rmsd_mean_A": pk_m,
        "md30_pocket_rmsd_rep_sd_A": pk_s,
        "md30_pocket_rmsd_block_sem_A": _mean_only("pocket_rmsd_block_sem_A", 3),
        "md30_nt_rmsd_mean_A": nt_m,
        "md30_nt_rmsd_rep_sd_A": nt_s,
        "md30_lobe_open_mean_dA": lobe_m,
        "md30_dual_anchor_occ_mean": occ_m,
        "md30_dual_anchor_occ_sd": occ_s,
        "md30_dG_MMGBSA_mean_kcal": dg_m,
        "md30_dG_MMGBSA_rep_sd_kcal": dg_s,
        "md30_dG_MMGBSA_block_sem_kcal": _mean_only("dG_MMGBSA_block_sem_kcal", 2),
        "md30_dG_plus_strain_mean_kcal": dgs_m,
        "md30_dG_plus_strain_rep_sd_kcal": dgs_s,
        "md30_half_drift_dG_kcal": _mean_only("convergence_half_drift_dG_kcal", 2),
        "md30_half_drift_pkt_A": _mean_only("convergence_half_drift_pkt_A", 3),
    }
    return rec


def load_md30_records(source_path: str | Path) -> list[dict[str, Any]]:
    """Load 30 ns x 3 MD summaries from a directory of rep*/summary.json, a master/summary CSV, or a JSON file."""
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"MD30 source not found: {p}")

    records: list[dict[str, Any]] = []

    if p.is_dir():
        # Prefer rep*/summary.json hierarchy produced by run_colab_long_md.py
        grouped: dict[str, list[dict[str, Any]]] = {}
        for sp in sorted(p.rglob("summary.json")):
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict) or ("dG_MMGBSA_mean_kcal" not in data and "pocket_rmsd_mean_A" not in data):
                continue
            tag = str(data.get("cliff_tag") or sp.parent.parent.name or sp.parent.name)
            grouped.setdefault(tag, []).append(data)
        if grouped:
            for tag, reps in grouped.items():
                records.append(_aggregate_rep_summaries(tag, reps))
            return records

        # Fallback: check for known summary CSV / JSON inside the directory
        for cand_name in ("all28_30ns_x3_master_table.csv", "long_md_summary_table.csv", "long_md_aggregate_summary.json"):
            cp = p / cand_name
            if cp.is_file():
                return load_md30_records(cp)
        raise ValueError(f"No replicate summary.json or MD30 summary CSV/JSON found under directory: {p}")

    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        delim = "\t" if suf == ".tsv" else ","
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for idx, r in enumerate(csv.DictReader(f, delimiter=delim), start=1):
                md_norm = normalize_md30_dict(r)
                if md_norm is None:
                    continue
                sid = (r.get("sample_id") or r.get("query_id") or r.get("label") or r.get("cliff_tag") or f"MD{idx}").strip()
                tag = (r.get("cliff_tag") or sid).strip()
                cy = _to_float(r.get("casr_y"))
                rec = {
                    "cliff_tag": tag,
                    "sample_id": sid,
                    "residues": (r.get("residues") or "").strip(),
                    "smiles": (r.get("smiles") or r.get("isomeric_smiles") or "").strip(),
                    "cliff_family": (r.get("cliff_family") or r.get("role") or "").strip(),
                    "cohort_role": (r.get("cohort_role") or r.get("role") or "").strip(),
                    "casr_y": int(cy) if cy is not None else None,
                    "md_pocket_rmsd_24ps_A": _pick_metric(r, "md_pocket_rmsd_A", "md24_pocket_rmsd_A"),
                    "md_nt_rmsd_final_24ps_A": _pick_metric(r, "md_nt_rmsd_final", "md24_nt_rmsd_final"),
                    "oof_prob_2d": _pick_metric(r, "oof_prob_best", "oof_prob_2d", "casr_prob"),
                    **md_norm,
                }
                records.append(rec)
        return records

    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, dict):
            # Support run_colab_long_md.py long_md_aggregate_summary.json ({tag: {"replicates": [...]}})
            if raw and all(isinstance(v, dict) and "replicates" in v for v in raw.values()):
                for tag, blk in raw.items():
                    reps = blk.get("replicates") or []
                    if reps:
                        records.append(_aggregate_rep_summaries(tag, reps))
                return records
            if "records" in raw and isinstance(raw["records"], list):
                items = raw["records"]
            elif "results" in raw and isinstance(raw["results"], list):
                items = raw["results"]
            else:
                items = [raw]
        else:
            raise ValueError(f"Unsupported JSON format in {p}")

        for idx, it in enumerate(items, start=1):
            if not isinstance(it, dict):
                continue
            md_src = it.get("md30") if isinstance(it.get("md30"), dict) else it
            md_norm = normalize_md30_dict(md_src)
            if md_norm is None:
                continue
            sid = str(it.get("sample_id") or it.get("query_id") or it.get("label") or it.get("cliff_tag") or f"MD{idx}").strip()
            tag = str(it.get("cliff_tag") or sid).strip()
            cy = _to_float(it.get("casr_y"))
            records.append({
                "cliff_tag": tag,
                "sample_id": sid,
                "residues": str(it.get("residues") or "").strip(),
                "smiles": str(it.get("smiles") or it.get("isomeric_smiles") or "").strip(),
                "cliff_family": str(it.get("cliff_family") or it.get("role") or "").strip(),
                "cohort_role": str(it.get("cohort_role") or it.get("role") or "").strip(),
                "casr_y": int(cy) if cy is not None else None,
                "md_pocket_rmsd_24ps_A": _pick_metric(it, "md_pocket_rmsd_A", "md24_pocket_rmsd_A"),
                "md_nt_rmsd_final_24ps_A": _pick_metric(it, "md_nt_rmsd_final", "md24_nt_rmsd_final"),
                "oof_prob_2d": _pick_metric(it, "oof_prob_best", "oof_prob_2d", "casr_prob"),
                **md_norm,
            })
        return records

    raise ValueError(f"Unsupported MD30 file format '{p.suffix}' (expected directory, .csv, .tsv, or .json).")


def prepare_md30_bundle(
    stage_a_items: list[dict[str, Any]],
    out_dir: str | Path,
) -> dict[str, Any]:
    """Export a self-contained 30 ns x 3 OpenMM MD bundle (WSL2 / Colab / Cloud GPU ready) from Stage A results."""
    out_root = Path(out_dir)
    lig_dir = out_root / "ligands"
    lig_dir.mkdir(parents=True, exist_ok=True)

    # Copy native TRP & runner script
    trp_dst = out_root / "native_5K5S_TRP.pdb"
    shutil.copy2(DATA_3D_DIR / "native_5K5S_TRP.pdb", trp_dst)
    runner_src = ROOT / "scripts" / "run_colab_long_md.py"
    if runner_src.is_file():
        shutil.copy2(runner_src, out_root / "run_colab_long_md.py")

    # Prepare clean pH 7.4 5K5S VFT receptor PDB (reuse pre-built bundle if sibling exists, else PDBFixer)
    rec_dst = out_root / "5K5S_vft_clean_ph74.pdb"
    sibling_rec = ROOT.parent / "cloud_md_bundle" / "5K5S_vft_clean_ph74.pdb"
    rec_ready = False
    if sibling_rec.is_file():
        shutil.copy2(sibling_rec, rec_dst)
        rec_ready = True
    else:
        try:
            from openmm import app as mm_app

            rc = _get_stage_b_receptor_cache()
            with rec_dst.open("w", encoding="utf-8") as f:
                mm_app.PDBFile.writeFile(rc["rec_top"], rc["rec_pos"], f, keepIds=True)
            rec_ready = True
        except Exception:
            shutil.copy2(DATA_3D_DIR / "5K5S_chainA_vft.pdb", rec_dst)

    manifest: list[dict[str, Any]] = []
    xml_ready_n = 0
    for idx, item in enumerate(stage_a_items, start=1):
        res_a = item.get("result_3d") or item
        if not res_a.get("anchor_found") or not res_a.get("ligand_sdf"):
            continue
        raw_id = str(item.get("query_id") or res_a.get("sample_id") or res_a.get("label") or f"cand_{idx:02d}")
        safe_tag = re.sub(r"[^A-Za-z0-9_]+", "_", raw_id).strip("_")[:32] or f"cand_{idx:02d}"
        rdmol = Chem.MolFromMolBlock(res_a["ligand_sdf"], removeHs=False)
        if rdmol is None:
            continue
        _, anchor_info = _find_anchor_atoms(rdmol)
        if anchor_info is None:
            continue
        n_idx, ca_idx, cooh_idxs, _ = anchor_info
        lig_heavy_local = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetAtomicNum() > 1]

        pose_pdb_rel = f"ligands/{safe_tag}_pose.pdb"
        pose_sdf_rel = f"ligands/{safe_tag}_pose.sdf"
        (out_root / pose_sdf_rel).write_text(res_a["ligand_sdf"], encoding="utf-8")

        ff_xml_rel: str | None = None
        try:
            from openmm import app as mm_app

            lig_xml, lig_top, lig_pos = _openff_mol_to_openmm_xml(rdmol, "LIG")
            ff_xml_rel = f"ligands/{safe_tag}_ff.xml"
            (out_root / ff_xml_rel).write_text(lig_xml, encoding="utf-8")
            with (out_root / pose_pdb_rel).open("w", encoding="utf-8") as f:
                mm_app.PDBFile.writeFile(lig_top, lig_pos, f, keepIds=True)
            xml_ready_n += 1
        except Exception:
            (out_root / pose_pdb_rel).write_text(mol_to_hetatm_pdb(rdmol, resname="LIG", chain="L", resseq=901), encoding="utf-8")

        sa = res_a.get("stage_a") or {}
        manifest.append({
            "cliff_tag": safe_tag,
            "sample_id": str(item.get("label") or res_a.get("label") or raw_id),
            "residues": str(item.get("residues") or ""),
            "smiles": str(res_a.get("smiles") or ""),
            "casr_y": item.get("casr_y"),
            "role": str(item.get("role") or "CLI_Candidate"),
            "anc_cb_cos": float(sa.get("ens_cb_cos") or 0.0),
            "anc_strain_kcal": float(sa.get("ens_strain_kcal") or 0.0),
            "n_atoms": int(rdmol.GetNumAtoms()),
            "n_heavy": int(len(lig_heavy_local)),
            "n_idx": int(n_idx),
            "ca_idx": int(ca_idx),
            "cooh_idxs": [int(x) for x in cooh_idxs],
            "lig_heavy_local": [int(x) for x in lig_heavy_local],
            "ff_xml": ff_xml_rel,
            "pose_pdb": pose_pdb_rel,
            "pose_sdf": pose_sdf_rel,
        })

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "bundle_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "n_peptides": len(manifest),
        "n_openff_xml_ready": xml_ready_n,
        "receptor_ph74_ready": rec_ready,
        "run_command_hint": (
            f"python run_colab_long_md.py --bundle-dir \"{out_root}\" "
            f"--work-dir \"{out_root / 'work'}\" --sync-dir \"{out_root / 'outputs'}\" "
            f"--prod-ns 30.0 --reps 3"
        ),
    }


def run_local_md30_for_peptide(
    stage_a_res: dict[str, Any],
    out_dir: str | Path,
    query_id: str = "cand_01",
    prod_ns: float = 30.0,
    n_reps: int = 3,
    equil_start_ns: float | None = None,
) -> dict[str, Any]:
    """Opt-in local GPU runner for long explicit-water MD (default 30 ns x 3 via run_colab_long_md.py)."""
    caps = detect_capabilities()
    if not caps["stage_b_gpu_md"]:
        raise RuntimeError(f"Local GPU OpenMM/OpenFF stack unavailable for --run-md30: {caps['md_status_note']}")

    out_root = Path(out_dir)
    bundle_info = prepare_md30_bundle([{"query_id": query_id, "result_3d": stage_a_res}], out_root)
    if bundle_info["n_peptides"] == 0 or bundle_info["n_openff_xml_ready"] == 0:
        raise RuntimeError("Failed to parameterize ligand OpenFF Sage 2.2.1 + NAGL XML for local 30 ns MD.")

    manifest = json.loads(Path(bundle_info["manifest_path"]).read_text(encoding="utf-8"))
    tag = manifest[0]["cliff_tag"]
    work_dir = out_root / "work"
    sync_dir = out_root / "outputs"
    work_dir.mkdir(parents=True, exist_ok=True)
    sync_dir.mkdir(parents=True, exist_ok=True)

    eq_start = equil_start_ns if equil_start_ns is not None else (10.0 if prod_ns >= 15.0 else round(prod_ns * 0.33, 2))
    cmd = [
        sys.executable,
        str(out_root / "run_colab_long_md.py"),
        "--bundle-dir", str(out_root),
        "--work-dir", str(work_dir),
        "--sync-dir", str(sync_dir),
        "--tags", tag,
        "--prod-ns", str(float(prod_ns)),
        "--reps", str(int(n_reps)),
        "--equil-start-ns", str(float(eq_start)),
        "--equil-end-ns", str(float(prod_ns)),
    ]
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"run_colab_long_md.py exited with code {proc.returncode}")

    recs = load_md30_records(sync_dir)
    for r in recs:
        if r.get("cliff_tag") == tag:
            return r
    if recs:
        return recs[0]
    raise RuntimeError(f"No replicate summary.json generated under {sync_dir}")


# ==================== SESSION CACHE, BATCH PARSING/DEDUP & EXPORT ====================

def canonicalize_smiles_3d(smiles: str) -> str | None:
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)


def lookup_cached_3d(
    smiles: str,
    stage: str = "stage_a",
    n_confs: int = 84,
    use_vina: bool = False,
    prefer_precomputed: bool = True,
) -> dict[str, Any] | None:
    """Lookup instant cached 3D result: 28-peptide P1.5 benchmark -> live Stage B cache -> live Stage A cache."""
    can = canonicalize_smiles_3d(smiles)
    if not can:
        return None
    if prefer_precomputed:
        pre = get_3d_library().lookup_by_smiles(can)
        if pre is not None:
            return pre
    with _LIVE_CACHE_LOCK:
        hit_b = _LIVE_STAGE_B_CACHE.get(can)
        if hit_b is not None:
            return dict(hit_b)
        if stage == "stage_a":
            hit_a = _LIVE_STAGE_A_CACHE.get((can, int(n_confs), bool(use_vina)))
            if hit_a is not None:
                return dict(hit_a)
            # Also reuse higher-conformer Stage A cache with matching Vina setting
            if n_confs < 84:
                hit_a84 = _LIVE_STAGE_A_CACHE.get((can, 84, bool(use_vina)))
                if hit_a84 is not None:
                    return dict(hit_a84)
    return None


def store_live_3d_cache(result: dict[str, Any], n_confs: int = 84, use_vina: bool = False) -> None:
    smi = result.get("smiles")
    can = canonicalize_smiles_3d(smi) if smi else None
    if not can:
        return
    with _LIVE_CACHE_LOCK:
        if result.get("stage_b") is not None and result.get("explicit_water") is not None:
            _LIVE_STAGE_B_CACHE[can] = result
            if len(_LIVE_STAGE_B_CACHE) > _MAX_LIVE_STAGE_B:
                _LIVE_STAGE_B_CACHE.pop(next(iter(_LIVE_STAGE_B_CACHE)))
        else:
            key = (can, int(n_confs), bool(use_vina))
            _LIVE_STAGE_A_CACHE[key] = result
            if len(_LIVE_STAGE_A_CACHE) > _MAX_LIVE_STAGE_A:
                _LIVE_STAGE_A_CACHE.pop(next(iter(_LIVE_STAGE_A_CACHE)))


def _looks_like_smiles(token: str) -> bool:
    t = token.strip()
    if not t or " " in t:
        return False
    # Presence of explicit SMILES syntax tokens that never appear in standard peptide shorthand
    if any(ch in t for ch in ("=", "#", "@", "\\", "/")) or ("(" in t and ")" in t and "C" in t):
        return Chem.MolFromSmiles(t) is not None
    if re.search(r"[cnops]\d|[CNOPS]\d", t):
        return Chem.MolFromSmiles(t) is not None
    return False


def _parse_single_3d_entry(
    raw_seq: str,
    raw_smi: str,
    query_id: str,
    gamma_sites: Any = None,
    d_sites: Any = None,
) -> tuple[str, str, str]:
    """Return (canonical_isomeric_smiles, compact_label, input_display)."""
    from core.peptide_parser import parse_peptide, parse_smiles_input

    smi_str = (raw_smi or "").strip()
    seq_str = (raw_seq or "").strip()

    if smi_str:
        parsed, _ = parse_smiles_input(smi_str, label=query_id or None)
        return parsed.isomeric_smiles, (seq_str or query_id or parsed.compact_label), smi_str

    if not seq_str:
        raise ValueError("Empty peptide sequence and SMILES.")

    # Auto-detect raw SMILES pasted into sequence text
    if _looks_like_smiles(seq_str):
        parsed, _ = parse_smiles_input(seq_str, label=query_id or None)
        return parsed.isomeric_smiles, (query_id or parsed.compact_label), seq_str

    try:
        parsed, _ = parse_peptide(seq_str, gamma_sites=gamma_sites, d_sites=d_sites)
        return parsed.isomeric_smiles, parsed.compact_label, seq_str
    except ValueError as seq_err:
        # Final fallback: try parsing as SMILES in case user pasted simple linear SMILES like NCC(=O)O
        if Chem.MolFromSmiles(seq_str) is not None:
            parsed, _ = parse_smiles_input(seq_str, label=query_id or None)
            return parsed.isomeric_smiles, (query_id or parsed.compact_label), seq_str
        raise seq_err


def parse_3d_batch_inputs(
    text: str = "",
    filename: str | None = None,
    file_bytes: bytes | None = None,
    structured_items: list[dict[str, Any]] | None = None,
    max_items: int = MAX_3D_BATCH,
) -> dict[str, Any]:
    """Parse multi-line text, uploaded CSV/XLSX/TXT/FASTA, and/or structured items with canonical SMILES dedup."""
    from core.batch_io import parse_batch_bytes

    raw_records: list[dict[str, Any]] = []

    # 1. Structured items (e.g. transferred directly from Page 1 Dual-Track Batch)
    for idx, it in enumerate(structured_items or [], start=1):
        raw_records.append({
            "row": idx,
            "query_id": str(it.get("query_id") or it.get("label") or f"P{idx}").strip(),
            "sequence": str(it.get("sequence") or it.get("label") or "").strip(),
            "smiles": str(it.get("smiles") or "").strip(),
            "gamma_sites": it.get("gamma_sites"),
            "d_sites": it.get("d_sites"),
        })

    # 2. Uploaded file (reuses Page 1 parser: CSV/TSV/XLSX/TXT/FASTA)
    if file_bytes and filename:
        file_rows = parse_batch_bytes(filename, file_bytes)
        for r in file_rows:
            raw_records.append({
                "row": r.get("row", len(raw_records) + 1),
                "query_id": str(r.get("query_id") or f"F{len(raw_records) + 1}").strip(),
                "sequence": str(r.get("sequence") or "").strip(),
                "smiles": str(r.get("smiles") or "").strip(),
                "gamma_sites": r.get("gamma_sites"),
                "d_sites": r.get("d_sites"),
            })

    # 3. Multi-line text input (supports `seq`, `smiles`, `ID, seq/smiles`, or `ID\tseq/smiles`)
    if text and text.strip():
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for line_no, raw_ln in enumerate(lines, start=1):
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            # Skip obvious header lines like "id,sequence" or "sequence,smiles"
            if line_no == 1 and re.match(r"^(id|name|sample_id|sequence|seq|peptide|smiles|编号|序列)[\t,;]", ln.lower()):
                continue
            qid = f"Q{len(raw_records) + 1}"
            seq_tok = ln
            smi_tok = ""
            if "\t" in ln:
                parts = [p.strip() for p in ln.split("\t") if p.strip()]
                if len(parts) >= 2:
                    qid, seq_tok = parts[0], parts[1]
            elif "," in ln:
                # Only split on first comma when the line is NOT itself a SMILES (SMILES never has commas!)
                parts = [p.strip() for p in ln.split(",", 1)]
                if len(parts) == 2 and parts[0] and parts[1]:
                    qid, seq_tok = parts[0], parts[1]
            raw_records.append({
                "row": len(raw_records) + 1,
                "query_id": qid,
                "sequence": seq_tok,
                "smiles": smi_tok,
                "gamma_sites": None,
                "d_sites": None,
            })

    if not raw_records:
        raise ValueError("未检测到有效输入，请粘贴多行序列/SMILES 或上传批量文件。")

    unique_items: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    seen_smiles: dict[str, str] = {}
    n_duplicates = 0

    for rec in raw_records:
        try:
            can_smi, label, disp = _parse_single_3d_entry(
                rec["sequence"], rec["smiles"], rec["query_id"], rec.get("gamma_sites"), rec.get("d_sites")
            )
            if can_smi in seen_smiles:
                n_duplicates += 1
                continue
            seen_smiles[can_smi] = label
            unique_items.append({
                "index": len(unique_items),
                "query_id": rec["query_id"],
                "label": label,
                "input_raw": disp,
                "smiles": can_smi,
            })
        except Exception as exc:
            parse_errors.append({
                "row": rec["row"],
                "query_id": rec["query_id"],
                "input_raw": rec["sequence"] or rec["smiles"],
                "error": str(exc),
            })

    if not unique_items:
        sample_err = parse_errors[0]["error"] if parse_errors else "无效输入"
        raise ValueError(f"所有输入均解析失败（共 {len(parse_errors)} 条错误，首条：{sample_err}）。")

    if len(unique_items) > max_items:
        raise ValueError(
            f"去重后共 {len(unique_items)} 条独立分子，超过单次 3D 批量上限 {max_items} 条。请缩减列表或先在「01 · 母肽双轨预测」筛出 Top-{max_items} 候选再送入。"
        )

    return {
        "n_submitted": len(raw_records),
        "n_unique": len(unique_items),
        "n_duplicates_removed": n_duplicates,
        "items": unique_items,
        "parse_errors": parse_errors,
    }


def summarize_3d_batch_item(
    item_meta: dict[str, Any],
    result: dict[str, Any] | None,
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    """Build lightweight row summary for streaming poll responses (no heavy PDB/water blobs)."""
    base = {
        "index": item_meta["index"],
        "query_id": item_meta["query_id"],
        "label": item_meta["label"],
        "input_raw": item_meta["input_raw"],
        "smiles": item_meta["smiles"],
        "status": status,  # queued | running_a | done_a | queued_b | running_b | done_b | error | cancelled
        "error": error,
        "source": None,
        "anchor_found": None,
        "verdict_code": None,
        "final_light": None,
        "decision_layer": None,
        "comp2": None,
        "comp3": None,
        "comp30_full": None,
        "qc_pass": None,
        "sar_cliff_level": None,
        "n_green": 0,
        "n_amber": 0,
        "n_red": 0,
        "has_stage_b": False,
        "has_md30": False,
        "has_explicit_water": False,
        "anc_cb_cos": None,
        "anc_strain_kcal": None,
        "ens_local_vina": None,
        "md_pocket_rmsd_A": None,
        "md_nt_rmsd_final": None,
        "md_pocket_waters_35A": None,
        "dG_MMGBSA_kcal": None,
        "dG_MMGBSA_plus_strain": None,
        "md30_dG_plus_strain": None,
        "md30_dual_anchor_occ": None,
        "md30_lobe_open_dA": None,
        "elapsed_s": None,
    }
    if not result:
        return base

    v = result.get("verdict") or {}
    sa = result.get("stage_a") or {}
    sb = result.get("stage_b") or None
    m30 = result.get("md30") or None
    ew = result.get("explicit_water")
    base.update({
        "label": result.get("label") or base["label"],
        "source": result.get("source"),
        "anchor_found": bool(result.get("anchor_found")),
        "verdict_code": v.get("verdict_code"),
        "final_light": v.get("final_light"),
        "decision_layer": v.get("decision_layer"),
        "comp2": v.get("comp2"),
        "comp3": v.get("comp3"),
        "comp30_full": v.get("comp30_full"),
        "qc_pass": v.get("qc_pass"),
        "sar_cliff_level": v.get("sar_cliff_level"),
        "n_green": int(v.get("n_green", 0)),
        "n_amber": int(v.get("n_amber", 0)),
        "n_red": int(v.get("n_red", 0)),
        "has_stage_b": sb is not None,
        "has_md30": m30 is not None,
        "has_explicit_water": bool(ew and ew.get("frames")),
        "anc_cb_cos": sa.get("ens_cb_cos"),
        "anc_strain_kcal": sa.get("ens_strain_kcal"),
        "ens_local_vina": sa.get("ens_local_vina"),
        "md_pocket_rmsd_A": sb.get("md_pocket_rmsd_A") if sb else None,
        "md_nt_rmsd_final": sb.get("md_nt_rmsd_final") if sb else None,
        "md_pocket_waters_35A": sb.get("md_pocket_waters_35A") if sb else None,
        "dG_MMGBSA_kcal": sb.get("dG_MMGBSA_kcal") if sb else None,
        "dG_MMGBSA_plus_strain": sb.get("dG_MMGBSA_plus_strain") if sb else None,
        "md30_dG_plus_strain": m30.get("md30_dG_plus_strain_mean_kcal") if m30 else None,
        "md30_dual_anchor_occ": m30.get("md30_dual_anchor_occ_mean") if m30 else None,
        "md30_lobe_open_dA": m30.get("md30_lobe_open_mean_dA") if m30 else None,
        "elapsed_s": result.get("elapsed_s"),
    })
    return base


_BATCH_3D_EXPORT_COLS = [
    ("query_id", "Query ID"),
    ("label", "Peptide / Label"),
    ("smiles", "Isomeric SMILES"),
    ("status", "Status"),
    ("source", "Compute Source"),
    ("verdict_code", "3-Tier Verdict"),
    ("final_light", "Traffic Light"),
    ("decision_layer", "Decision Layer"),
    ("comp2", "L2 comp2 (Stage A)"),
    ("comp3", "L2 comp3 (Stage A+24ps)"),
    ("anc_cb_cos", "Cbeta Cos"),
    ("anc_strain_kcal", "Anchored Strain (kcal/mol)"),
    ("ens_local_vina", "Anchored Vina (kcal/mol)"),
    ("md_pocket_rmsd_A", "24ps Pocket RMSD (A)"),
    ("md_nt_rmsd_final", "24ps Final ntRMSD (A)"),
    ("md_pocket_waters_35A", "MD Pocket H2O (3.5 A)"),
    ("dG_MMGBSA_kcal", "24ps MM-GBSA dG (kcal/mol)"),
    ("dG_MMGBSA_plus_strain", "24ps MM-GBSA + Strain"),
    ("md30_dG_plus_strain", "30nsx3 dG + Strain"),
    ("md30_dual_anchor_occ", "30nsx3 Dual Anchor Occ"),
    ("md30_lobe_open_dA", "30nsx3 VFT Lobe Open (A)"),
    ("qc_pass", "30nsx3 QC Pass"),
    ("sar_cliff_level", "SAR Delta Flag"),
    ("elapsed_s", "Elapsed (s)"),
    ("error", "Error"),
]


def export_3d_batch_csv(items: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([hdr for _, hdr in _BATCH_3D_EXPORT_COLS])
    for it in items:
        writer.writerow(["" if it.get(k) is None else it.get(k) for k, _ in _BATCH_3D_EXPORT_COLS])
    return buf.getvalue().encode("utf-8-sig")


def export_3d_batch_xlsx(items: list[dict[str, Any]]) -> bytes:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "KokumiLei_3D_Filter"

    header_fill = PatternFill("solid", fgColor="16324F")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    verdict_fills = {
        "pass_all_4": PatternFill("solid", fgColor="DCFCE7"),
        "pass_stage_a": PatternFill("solid", fgColor="E0F2FE"),
        "borderline_stress": PatternFill("solid", fgColor="FEF3C7"),
        "non_gamma_caution": PatternFill("solid", fgColor="FFEDD5"),
        "cliff_alert": PatternFill("solid", fgColor="FEE2E2"),
        "anchor_blocked": PatternFill("solid", fgColor="FEE2E2"),
    }
    light_fills = {
        "green": PatternFill("solid", fgColor="DCFCE7"),
        "amber": PatternFill("solid", fgColor="FEF3C7"),
        "red": PatternFill("solid", fgColor="FEE2E2"),
    }

    ws.append([hdr for _, hdr in _BATCH_3D_EXPORT_COLS])
    for ci in range(1, len(_BATCH_3D_EXPORT_COLS) + 1):
        c = ws.cell(row=1, column=ci)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    for ri, it in enumerate(items, start=2):
        ws.append([it.get(k) for k, _ in _BATCH_3D_EXPORT_COLS])
        fill = verdict_fills.get(it.get("verdict_code") or "")
        if fill is not None:
            ws.cell(row=ri, column=6).fill = fill
        lfill = light_fills.get(it.get("final_light") or "")
        if lfill is not None:
            ws.cell(row=ri, column=7).fill = lfill

    ws.freeze_panes = "A2"
    widths = [12, 22, 34, 12, 22, 20, 14, 18, 16, 18, 13, 20, 18, 18, 18, 18, 20, 20, 18, 20, 20, 14, 16, 12, 24]
    for ci, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(ci)
        ws.column_dimensions[col_letter].width = w

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
