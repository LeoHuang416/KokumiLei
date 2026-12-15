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

# Validated P1.5 physical filter thresholds
THRESHOLDS = {
    "anc_cb_cos": {"pass": 0.95, "warn": 0.90, "higher_better": True},
    "anc_strain_kcal": {"pass": 18.0, "warn": 25.0, "higher_better": False},
    "md_pocket_rmsd_A": {"pass": 1.08, "warn": 1.15, "higher_better": False},
    "md_nt_rmsd_final": {"pass": 1.00, "warn": 1.50, "higher_better": False},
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


# ==================== FOUR-LIGHT VERDICT EVALUATOR ====================

def _light_status(metric: str, val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "pending"
    cfg = THRESHOLDS[metric]
    if cfg["higher_better"]:
        if val >= cfg["pass"]:
            return "green"
        if val >= cfg["warn"]:
            return "amber"
        return "red"
    if val <= cfg["pass"]:
        return "green"
    if val <= cfg["warn"]:
        return "amber"
    return "red"


def evaluate_four_lights(
    anc_cb_cos: float | None,
    anc_strain_kcal: float | None,
    md_pocket_rmsd_A: float | None = None,
    md_nt_rmsd_final: float | None = None,
    anchor_type: str = "gamma_zwitterion",
) -> dict[str, Any]:
    lights = {
        "anc_cb_cos": {
            "value": round(float(anc_cb_cos), 3) if anc_cb_cos is not None else None,
            "threshold": "≥ 0.95",
            "status": _light_status("anc_cb_cos", anc_cb_cos),
        },
        "anc_strain_kcal": {
            "value": round(float(anc_strain_kcal), 2) if anc_strain_kcal is not None else None,
            "threshold": "≤ 18.0 kcal/mol",
            "status": _light_status("anc_strain_kcal", anc_strain_kcal),
        },
        "md_pocket_rmsd_A": {
            "value": round(float(md_pocket_rmsd_A), 3) if md_pocket_rmsd_A is not None else None,
            "threshold": "≤ 1.08 Å",
            "status": _light_status("md_pocket_rmsd_A", md_pocket_rmsd_A),
        },
        "md_nt_rmsd_final": {
            "value": round(float(md_nt_rmsd_final), 3) if md_nt_rmsd_final is not None else None,
            "threshold": "≤ 1.00 Å",
            "status": _light_status("md_nt_rmsd_final", md_nt_rmsd_final),
        },
    }

    statuses = [v["status"] for v in lights.values()]
    evaluated = [s for s in statuses if s != "pending"]
    n_green = sum(1 for s in evaluated if s == "green")
    n_amber = sum(1 for s in evaluated if s == "amber")
    n_red = sum(1 for s in evaluated if s == "red")
    has_md = lights["md_pocket_rmsd_A"]["status"] != "pending"

    if anchor_type == "no_free_nterm":
        code = "anchor_blocked"
    elif anchor_type == "alpha_peptide":
        code = "non_gamma_caution" if n_red == 0 else "cliff_alert"
    elif n_red > 0:
        code = "cliff_alert"
    elif n_amber > 0:
        code = "borderline_stress"
    elif has_md and n_green == 4:
        code = "pass_all_4"
    elif (not has_md) and n_green == 2:
        code = "pass_stage_a"
    else:
        code = "borderline_stress"

    return {
        "verdict_code": code,
        "has_stage_b_md": has_md,
        "anchor_type": anchor_type,
        "n_evaluated": len(evaluated),
        "n_green": n_green,
        "n_amber": n_amber,
        "n_red": n_red,
        "lights": lights,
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
        self.report: dict[str, Any] = {}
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

        # Map neutral canonical SMILES from casr_clean.csv for instant query-to-precomputed matching
        sid_to_smi: dict[str, str] = {}
        casr_path = ROOT / "data" / "casr_clean.csv"
        if casr_path.is_file():
            with casr_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    smi_raw = r.get("isomeric_smiles") or r.get("smiles") or ""
                    m = Chem.MolFromSmiles(smi_raw)
                    if m is not None:
                        sid_to_smi[r["sample_id"]] = Chem.MolToSmiles(m, isomericSmiles=True, canonical=True)

        water_tags = self.available_water_tags()
        p15_path = DATA_3D_DIR / "p15_cliff_library.csv"
        if p15_path.is_file():
            with p15_path.open("r", encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    sid = r["sample_id"]
                    smi = sid_to_smi.get(sid, "")
                    anc_cb = float(r["anc_cb_cos"])
                    anc_st = float(r["anc_strain_kcal"])
                    pkt_r = float(r["md_pocket_rmsd_A"])
                    nt_f = float(r["md_nt_rmsd_final"])
                    is_alpha = sid.startswith("a-") or sid.startswith("α-")
                    anchor_type = "alpha_peptide" if is_alpha else "gamma_zwitterion"
                    verdict = evaluate_four_lights(anc_cb, anc_st, pkt_r, nt_f, anchor_type=anchor_type)
                    rec = {
                        "cliff_tag": r["cliff_tag"],
                        "sample_id": sid,
                        "residues": r["residues"],
                        "smiles": smi,
                        "cliff_family": r["cliff_family"],
                        "cohort_role": r["cohort_role"],
                        "casr_y": int(r["casr_y"]),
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
                        "has_water_cache": r["cliff_tag"] in water_tags,
                        "verdict": verdict,
                    }
                    self.p15_rows.append(rec)
                    self.p15_by_tag[r["cliff_tag"]] = rec
                    self.p15_by_sid[sid] = rec
                    if smi:
                        self.p15_by_smiles[smi] = rec

        rep_path = DATA_3D_DIR / "p15_mechanistic_report.json"
        if rep_path.is_file():
            self.report = json.loads(rep_path.read_text(encoding="utf-8"))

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
        "n_green": 0,
        "n_amber": 0,
        "n_red": 0,
        "has_stage_b": False,
        "has_explicit_water": False,
        "anc_cb_cos": None,
        "anc_strain_kcal": None,
        "ens_local_vina": None,
        "md_pocket_rmsd_A": None,
        "md_nt_rmsd_final": None,
        "md_pocket_waters_35A": None,
        "dG_MMGBSA_kcal": None,
        "dG_MMGBSA_plus_strain": None,
        "elapsed_s": None,
    }
    if not result:
        return base

    v = result.get("verdict") or {}
    sa = result.get("stage_a") or {}
    sb = result.get("stage_b") or None
    ew = result.get("explicit_water")
    base.update({
        "label": result.get("label") or base["label"],
        "source": result.get("source"),
        "anchor_found": bool(result.get("anchor_found")),
        "verdict_code": v.get("verdict_code"),
        "n_green": int(v.get("n_green", 0)),
        "n_amber": int(v.get("n_amber", 0)),
        "n_red": int(v.get("n_red", 0)),
        "has_stage_b": sb is not None,
        "has_explicit_water": bool(ew and ew.get("frames")),
        "anc_cb_cos": sa.get("ens_cb_cos"),
        "anc_strain_kcal": sa.get("ens_strain_kcal"),
        "ens_local_vina": sa.get("ens_local_vina"),
        "md_pocket_rmsd_A": sb.get("md_pocket_rmsd_A") if sb else None,
        "md_nt_rmsd_final": sb.get("md_nt_rmsd_final") if sb else None,
        "md_pocket_waters_35A": sb.get("md_pocket_waters_35A") if sb else None,
        "dG_MMGBSA_kcal": sb.get("dG_MMGBSA_kcal") if sb else None,
        "dG_MMGBSA_plus_strain": sb.get("dG_MMGBSA_plus_strain") if sb else None,
        "elapsed_s": result.get("elapsed_s"),
    })
    return base


_BATCH_3D_EXPORT_COLS = [
    ("query_id", "Query ID"),
    ("label", "Peptide / Label"),
    ("smiles", "Isomeric SMILES"),
    ("status", "Status"),
    ("source", "Compute Source"),
    ("verdict_code", "4-Light Verdict"),
    ("anc_cb_cos", "Cbeta Cos (>=0.95)"),
    ("anc_strain_kcal", "Anchored Strain (<=18 kcal/mol)"),
    ("ens_local_vina", "Anchored Vina (kcal/mol)"),
    ("md_pocket_rmsd_A", "MD Pocket RMSD (<=1.08 A)"),
    ("md_nt_rmsd_final", "MD Final ntRMSD (<=1.00 A)"),
    ("md_pocket_waters_35A", "MD Pocket H2O (3.5 A)"),
    ("dG_MMGBSA_kcal", "MM-GBSA dG (kcal/mol)"),
    ("dG_MMGBSA_plus_strain", "MM-GBSA + Strain (kcal/mol)"),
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

    ws.freeze_panes = "A2"
    widths = [12, 22, 34, 12, 22, 20, 16, 22, 18, 20, 20, 18, 18, 20, 12, 24]
    for ci, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(ci)
        ws.column_dimensions[col_letter].width = w

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
