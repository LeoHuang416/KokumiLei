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
    path = DATA_3D_DIR / f"native_{name}_TRP.pdb"
    pts: dict[str, np.ndarray] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            pts[ln[12:16].strip()] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    pts["COOH"] = np.mean([pts["C"], pts["O"], pts["OXT"]], axis=0)
    return pts


def _load_pocket_heavy_coords(name: str) -> np.ndarray:
    path = DATA_3D_DIR / f"{name}_vft_pocket.pdb"
    coords = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("ATOM"):
            elem = (ln[76:78].strip() or ln[12:16].strip()[0]).upper()
            if elem != "H":
                coords.append([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])])
    return np.asarray(coords, dtype=float)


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

    # MMFF94s optimization & global minimum energy
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    conf_energies: dict[int, float] = {}
    for cid in cids:
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=300)
                conf_energies[cid] = float(ff.CalcEnergy())
                continue
        uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        if uff is not None:
            uff.Minimize(maxIts=300)
            conf_energies[cid] = float(uff.CalcEnergy())
        else:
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


def run_stage_b_gpu_md(
    stage_a_res: dict[str, Any],
    progress_cb: Callable[[int, str], None] | None = None,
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
        from pdbfixer import PDBFixer

        t0 = time.perf_counter()
        KCAL = 1.0 / 4.184
        _prog(15, "Preparing 5K5S VFT receptor (AMBER ff14SB) and OpenFF Sage 2.2.1 + NAGL ligand...")

        rdmol = Chem.MolFromMolBlock(stage_a_res["ligand_sdf"], removeHs=False)
        anchor_type, anchor_info = _find_anchor_atoms(rdmol)
        assert anchor_info is not None
        n_idx, ca_idx, cooh_idxs, _ = anchor_info
        lig_heavy_local = [a.GetIdx() for a in rdmol.GetAtoms() if a.GetAtomicNum() > 1]

        fixer = PDBFixer(pdbfile=io.StringIO((DATA_3D_DIR / "5K5S_chainA_vft.pdb").read_text(encoding="utf-8")))
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.4)
        rec_top, rec_pos = fixer.topology, fixer.positions

        lig_xml, lig_top, lig_pos = _openff_mol_to_openmm_xml(rdmol, "LIG")
        ff_exp = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", io.StringIO(lig_xml))
        ff_vac = app.ForceField("amber14/protein.ff14SB.xml", io.StringIO(lig_xml))

        mod_comp = app.Modeller(rec_top, rec_pos)
        mod_comp.add(lig_top, lig_pos)
        n_rec = rec_top.getNumAtoms()
        n_tot = mod_comp.topology.getNumAtoms()

        trp_ref = _load_trp_ref("5K5S")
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

        pocket_ref_A = rec_pos_A0[pocket_heavy_idx]
        lobe_dist_ref_A = float(np.linalg.norm(rec_pos_A0[lb1_ca_idx].mean(axis=0) - rec_pos_A0[lb2_ca_idx].mean(axis=0)))

        _prog(28, "Solvating complex in dodecahedron explicit TIP3P water + 0.15 M NaCl...")
        mod_sol = app.Modeller(mod_comp.topology, mod_comp.positions)
        mod_sol.addSolvent(
            ff_exp, model="tip3p", padding=0.7 * unit.nanometer, boxShape="dodecahedron",
            ionicStrength=0.15 * unit.molar, neutralize=True,
        )
        water_o_idx = np.asarray([a.index for a in mod_sol.topology.atoms() if a.residue.name == "HOH" and a.name == "O"], dtype=int)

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

        def _execute_md(safe_1fs: bool = False):
            dt_prod = 0.001 if safe_1fs else 0.002
            n_eq2 = 8000 if safe_1fs else 4000
            n_snap_steps = 2000 if safe_1fs else 1000
            integ = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 5.0 / unit.picosecond, 0.001 * unit.picosecond)
            integ.setRandomNumberSeed(20261213 + (100 if safe_1fs else 0))
            sim = app.Simulation(mod_sol.topology, sys_exp, integ, plat, gprops)
            sim.context.setPositions(mod_sol.positions)

            _prog(38, f"L-BFGS induced-fit minimization on {caps['gpu_name']}...")
            sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=4000 if safe_1fs else 2500)

            _prog(50, "10 ps NVT induced-fit equilibration in explicit TIP3P water (300 K)...")
            sim.context.setVelocitiesToTemperature(50 * unit.kelvin, 20261213)
            sim.context.setParameter("k_lig", 500.0)
            sim.step(2000)
            integ.setStepSize(dt_prod * unit.picosecond)
            integ.setFriction(2.0 / unit.picosecond)
            sim.step(n_eq2)

            pos_eq = sim.context.getState(getPositions=True, enforcePeriodicBox=False).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
            lig_eq_heavy = pos_eq[[n_rec + i for i in lig_heavy_local]]

            sim.context.setParameter("k_lig", 0.0)
            ctx_c_full, ctx_c_vdw = _build_4comp_gbsa_contexts(ff_vac, mod_comp.topology, plat, gprops)
            ctx_r_full, ctx_r_vdw = _build_4comp_gbsa_contexts(app.ForceField("amber14/protein.ff14SB.xml"), rec_top, plat, gprops)
            ctx_l_full, ctx_l_vdw = _build_4comp_gbsa_contexts(ff_vac, lig_top, plat, gprops)

            vdws, elecs, gbs, sasas, tots = [], [], [], [], []
            nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs, hb_coohs, hb_nh3s, dual_ancs, wat_cnts = [], [], [], [], [], [], [], []
            final_pos_A = None
            try:
                for snap in range(12):
                    _prog(56 + int((snap + 1) * 3.2), f"Unrestrained explicit-water MD & MM-GBSA snapshot {snap + 1}/12 ({(snap + 1) * 2} ps)...")
                    sim.step(n_snap_steps)
                    st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
                    pos_nm = st.getPositions(asNumpy=True)
                    pos_A = pos_nm.value_in_unit(unit.angstrom)
                    final_pos_A = pos_A

                    cv, ce, cg, cs = _eval_4comp(ctx_c_full, ctx_c_vdw, pos_nm[:n_tot])
                    rv, re_, rg, rs = _eval_4comp(ctx_r_full, ctx_r_vdw, pos_nm[:n_rec])
                    lv, le_, lg, ls = _eval_4comp(ctx_l_full, ctx_l_vdw, pos_nm[n_rec:n_tot])
                    dv, de, dg, ds = cv - rv - lv, ce - re_ - le_, cg - rg - lg, cs - rs - ls
                    vdws.append(dv); elecs.append(de); gbs.append(dg); sasas.append(ds); tots.append(dv + de + dg + ds)

                    p_n = pos_A[n_rec + n_idx]
                    p_ca = pos_A[n_rec + ca_idx]
                    p_co = np.mean(pos_A[[n_rec + ci for ci in cooh_idxs]], axis=0)
                    nt_rmsd = math.sqrt((np.sum((p_n - trp_ref["N"]) ** 2) + np.sum((p_ca - trp_ref["CA"]) ** 2) + np.sum((p_co - trp_ref["COOH"]) ** 2)) / 3.0)
                    nt_rmsds.append(nt_rmsd)

                    lig_cur_heavy = pos_A[[n_rec + i for i in lig_heavy_local]]
                    lig_rmsds.append(float(np.sqrt(np.mean(np.sum((lig_cur_heavy - lig_eq_heavy) ** 2, axis=1)))))
                    pkt_rmsds.append(float(np.sqrt(np.mean(np.sum((pos_A[pocket_heavy_idx] - pocket_ref_A) ** 2, axis=1)))))
                    lobe_cur = float(np.linalg.norm(pos_A[lb1_ca_idx].mean(axis=0) - pos_A[lb2_ca_idx].mean(axis=0)))
                    lobe_dAs.append(lobe_cur - lobe_dist_ref_A)

                    co_pts = pos_A[[n_rec + ci for ci in cooh_idxs]]
                    ok_co = int(float(np.min(np.linalg.norm(co_pts[:, None, :] - pos_A[rec_cooh_idx][None, :, :], axis=2))) <= 3.5)
                    ok_nh = int(float(np.min(np.linalg.norm(pos_A[rec_nh3_idx] - p_n, axis=1))) <= 3.5)
                    hb_coohs.append(ok_co); hb_nh3s.append(ok_nh); dual_ancs.append(int(ok_co and ok_nh and nt_rmsd <= 2.0))

                    box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
                    box_inv = np.linalg.inv(box)
                    lig_ctr = lig_cur_heavy.mean(axis=0)
                    dw_frac = (pos_A[water_o_idx] - lig_ctr) @ box_inv
                    dw_frac -= np.round(dw_frac)
                    dw_mic = dw_frac @ box
                    near_w = dw_mic[np.linalg.norm(dw_mic, axis=1) <= 12.0] + lig_ctr
                    if len(near_w):
                        d_wl = np.min(np.linalg.norm(near_w[:, None, :] - lig_cur_heavy[None, :, :], axis=2), axis=1)
                        wat_cnts.append(int(np.sum(d_wl <= 3.5)))
                    else:
                        wat_cnts.append(0)
            finally:
                del ctx_c_full, ctx_c_vdw, ctx_r_full, ctx_r_vdw, ctx_l_full, ctx_l_vdw, sim
            return vdws, elecs, gbs, sasas, tots, nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs, hb_coohs, hb_nh3s, dual_ancs, wat_cnts, final_pos_A

        try:
            vdws, elecs, gbs, sasas, tots, nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs, hb_coohs, hb_nh3s, dual_ancs, wat_cnts, final_pos_A = _execute_md(False)
        except Exception:
            _prog(35, "Retrying with 4000-step minimization + 1 fs safe integration...")
            vdws, elecs, gbs, sasas, tots, nt_rmsds, lig_rmsds, pkt_rmsds, lobe_dAs, hb_coohs, hb_nh3s, dual_ancs, wat_cnts, final_pos_A = _execute_md(True)

        # Extract post-MD ligand SDF & relaxed 15 A pocket PDB
        md_lig = Chem.Mol(rdmol)
        conf_f = md_lig.GetConformer(0)
        for i in range(md_lig.GetNumAtoms()):
            xyz = final_pos_A[n_rec + i]
            conf_f.SetAtomPosition(i, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
        md_lig_sdf = Chem.MolToMolBlock(md_lig)

        # Write relaxed 15 A pocket heavy-atom PDB for accurate post-MD visualization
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
            "elapsed_s": round(float(stage_a_res["elapsed_s"]) + stage_b_data["elapsed_md_s"], 1),
        }


# ==================== PRECOMPUTED P1 (114) & P1.5 (28) BENCHMARK LIBRARY ====================

class Structure3DLibrary:
    def __init__(self) -> None:
        self.pocket_pdb_5k5s = (DATA_3D_DIR / "5K5S_vft_pocket.pdb").read_text(encoding="utf-8")
        self.native_trp_5k5s = (DATA_3D_DIR / "native_5K5S_TRP.pdb").read_text(encoding="utf-8")
        self.p1_rows: list[dict[str, Any]] = []
        self.p15_rows: list[dict[str, Any]] = []
        self.p15_by_tag: dict[str, dict[str, Any]] = {}
        self.p15_by_smiles: dict[str, dict[str, Any]] = {}
        self.p15_by_sid: dict[str, dict[str, Any]] = {}
        self.report: dict[str, Any] = {}
        self._load()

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
        sdf_path = CLIFF_POSES_DIR / f"5K5S_VFT_TRP_{tag}.sdf"
        lig_sdf = sdf_path.read_text(encoding="utf-8") if sdf_path.is_file() else None
        comp_pdb = build_complex_pdb(self.pocket_pdb_5k5s, lig_sdf) if lig_sdf else None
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
            "receptor_pocket_pdb": self.pocket_pdb_5k5s,
            "native_trp_pdb": self.native_trp_5k5s,
            "complex_pdb": comp_pdb,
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
