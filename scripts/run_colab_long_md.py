"""Self-Contained GPU Engine: Optimized 30 ns x 3 Replicates NPT MD (HMR 4 fs, TIP3P, 10 A Dodecahedron)
+ Standardized Last-20-ns (10-30 ns) 4-Block Averaged OBC2 MM-GBSA (+/- Block SEM & Replicate SD).

Zero RDKit / OpenFF / PDBFixer dependencies required — uses pre-serialized
5K5S_vft_clean_ph74.pdb (AMBER ff14SB) and OpenFF Sage 2.2.1 + NAGL AM1-BCC ligand XMLs.

Key resilience & statistical rigor features:
  - Runs at full speed on local NVMe SSD (--work-dir), atomically syncing to persistent storage
    (--sync-dir) every 1 ns so disconnects lose < 1-2 minutes of work.
  - Saves BOTH GPU-specific checkpoint (.chk) AND cross-GPU portable OpenMM XML state (.xml),
    enabling seamless resume across different GPUs (e.g., RTX 4070 <-> A100 <-> L40S <-> T4).
  - Multi-machine / multi-tab parallel safe: pass --tags / --rep-ids to split the 28 peptides
    across local RTX 4070 and Colab/secondary PCs, then merge via --extra-sync-dirs.
  - Standardized 10-30 ns (last 20 ns after 10 ns burn-in) analysis window with:
      * Flyvbjerg-Petersen 4 x 5 ns block-averaged +/- SEM & autocorrelation time (tau_int, N_eff)
      * First-half (10-20 ns) vs second-half (20-30 ns) descriptor plateau check
      * Between-replicate Mean +/- SD across 3 independent random-seed trajectories
      * Apples-to-apples windowing even when long 65-100 ns reference runs are included.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openmm as mm
from openmm import app, unit

KCAL = 1.0 / 4.184
BASE_SEED = 20261216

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

VFT_COOH_ANCHOR = {(145, "OG1"), (147, "N"), (147, "OG"), (168, "N"), (170, "OG"), (170, "N")}
VFT_NH3_ANCHOR = {(168, "O"), (170, "OG"), (297, "OE1"), (297, "OE2"), (170, "O"), (218, "OH")}
VFT_LB1_CA_RIDS = {145, 147, 168, 170}
VFT_LB2_CA_RIDS = {218, 297, 416}
BREAK_RIDS = {20, 119, 135, 359, 393, 530}


def load_trp_5k5s(trp_pdb: Path) -> dict[str, np.ndarray]:
    pts = {}
    for ln in trp_pdb.read_text(encoding="utf-8").splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            pts[ln[12:16].strip()] = np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=float)
    pts["COOH"] = np.mean([pts["C"], pts["O"], pts["OXT"]], axis=0)
    return pts


def select_best_platform(preferred: str | None = None):
    avail = [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
    order = [preferred] if preferred else ["CUDA", "OpenCL", "CPU"]
    for name in order:
        if name in avail:
            plat = mm.Platform.getPlatformByName(name)
            if name == "CUDA":
                return plat, {"Precision": "mixed"}
            if name == "OpenCL":
                return plat, {"OpenCLPlatformIndex": "0", "OpenCLDeviceIndex": "0", "Precision": "mixed"}
            return plat, {}
    raise RuntimeError(f"No usable OpenMM platform found in {avail}")


def kabsch_align(mobile: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cm = mobile.mean(axis=0)
    cr = ref.mean(axis=0)
    H = (mobile - cm).T @ (ref - cr)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    S = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ S @ U.T
    t = cr - cm @ R.T
    return R, t


def build_4comp_gbsa_contexts(ff_vac: app.ForceField, top: app.Topology, plat, props):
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

    ctx_full = mm.Context(sys_full, mm.VerletIntegrator(0.001), plat, props)
    ctx_vdw = mm.Context(sys_vdw, mm.VerletIntegrator(0.001), plat, props)
    return ctx_full, ctx_vdw


def eval_4comp(ctx_full, ctx_vdw, pos) -> tuple[float, float, float, float]:
    ctx_full.setPositions(pos)
    ctx_vdw.setPositions(pos)
    e_nb = ctx_full.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
    e_vdw = ctx_vdw.getState(getEnergy=True, groups={1}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
    e_elec = e_nb - e_vdw
    e_gb_tot = ctx_full.getState(getEnergy=True, groups={2}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
    e_gb_pol = ctx_full.getState(getEnergy=True, groups={3}).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) * KCAL
    e_sasa = e_gb_tot - e_gb_pol
    return e_vdw, e_elec, e_gb_pol, e_sasa


def atomic_copy(src: Path, dst: Path):
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_rep_dir(src_dir: Path, dst_dir: Path, include_dcd: bool = True):
    if src_dir.resolve() == dst_dir.resolve():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    names = ["system_solvated.pdb", "complex_dry.pdb", "prod_state.xml", "prod_checkpoint.chk", "frames_metrics.csv", "prod_log.txt", "summary.json"]
    if include_dcd:
        names.append("prod_traj_dry.dcd")
    for nm in names:
        s = src_dir / nm
        if s.exists():
            atomic_copy(s, dst_dir / nm)


def read_clean_frame_rows(csv_path: Path, fieldnames: list[str]) -> list[dict]:
    if not csv_path.exists():
        return []
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if all(k in r and r[k] not in (None, "") for k in fieldnames):
                try:
                    int(r["snap_idx"])
                    float(r["dG_MMGBSA_kcal"])
                    rows.append(r)
                except ValueError:
                    break
    return rows


def block_and_autocorr_stats(vals: list[float] | np.ndarray, dt_ns: float = 0.1, n_blocks: int = 4) -> dict:
    """Compute mean, frame SD, n-block (e.g., 4x5 ns) block-averaged SEM, and autocorrelation-corrected SEM."""
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "sd": 0.0, "block_sem": 0.0, "autocorr_sem": 0.0, "tau_int_ns": 0.0, "n_eff": 0.0}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    # Equal-block SEM (4 blocks across 20 ns = 5 ns/block)
    nb = min(n_blocks, n)
    if nb >= 2:
        bmeans = np.array([float(np.mean(c)) for c in np.array_split(arr, nb)])
        block_sem = float(np.std(bmeans, ddof=1) / math.sqrt(nb))
    else:
        block_sem = 0.0
    # Integrated autocorrelation time (initial positive sequence)
    if n >= 10 and sd > 1e-12:
        xc = arr - mean
        var = float(np.dot(xc, xc) / n)
        max_lag = min(n // 2, 150)
        g = 1.0
        for k in range(1, max_lag):
            acf_k = float(np.dot(xc[: n - k], xc[k:]) / ((n - k) * var))
            if acf_k <= 0.0:
                break
            g += 2.0 * (1.0 - k / n) * acf_k
        g = max(1.0, g)
        n_eff = n / g
        tau_int_ns = 0.5 * (g - 1.0) * dt_ns
        autocorr_sem = (sd / math.sqrt(n)) * math.sqrt(g)
    else:
        tau_int_ns = 0.0
        n_eff = float(n)
        autocorr_sem = sd / math.sqrt(max(1, n))
    return {
        "mean": mean,
        "sd": sd,
        "block_sem": block_sem,
        "autocorr_sem": autocorr_sem,
        "tau_int_ns": tau_int_ns,
        "n_eff": n_eff,
    }


def compute_rep_summary(
    entry: dict,
    rep_idx: int,
    seed_i: int,
    all_rows: list[dict],
    args: argparse.Namespace,
    dt_prod_fs: float,
    elapsed_s: float,
) -> dict:
    """Compute standardized burnin..burnin+window (default 10-30 ns) block-averaged summary from frame rows."""
    times = np.array([float(r["time_ns"]) for r in all_rows], dtype=float)
    t_max = float(times[-1]) if len(times) else 0.0
    dt_ns = float(args.snap_ps) / 1000.0
    burnin_ns = float(args.burnin_ns)
    win_ns = float(args.analysis_window_ns)
    win_end = burnin_ns + win_ns

    # Standardized apples-to-apples window: (burnin_ns, burnin_ns + analysis_window_ns]
    # Fallback cleanly to equil_frac tail if trajectory is shorter than burnin_ns + 2 ns
    if t_max >= burnin_ns + 2.0:
        eq_rows = [r for r in all_rows if burnin_ns < float(r["time_ns"]) <= win_end + 1e-6]
        if len(eq_rows) < 8:
            eq_start = min(len(all_rows) - 1, int(len(all_rows) * args.equil_frac))
            eq_rows = all_rows[eq_start:]
    else:
        eq_start = min(len(all_rows) - 1, int(len(all_rows) * args.equil_frac))
        eq_rows = all_rows[eq_start:]

    mid = len(eq_rows) // 2

    def _vals(sub, key):
        return [float(r[key]) for r in sub]

    def _mean(sub, key):
        return float(np.mean(_vals(sub, key)))

    st_pkt = block_and_autocorr_stats(_vals(eq_rows, "pocket_rmsd_A"), dt_ns=dt_ns, n_blocks=4)
    st_nt = block_and_autocorr_stats(_vals(eq_rows, "nt_rmsd_A"), dt_ns=dt_ns, n_blocks=4)
    st_bb = block_and_autocorr_stats(_vals(eq_rows, "bb_rmsd_A"), dt_ns=dt_ns, n_blocks=4)
    st_lobe = block_and_autocorr_stats(_vals(eq_rows, "lobe_open_dA"), dt_ns=dt_ns, n_blocks=4)
    st_dg = block_and_autocorr_stats(_vals(eq_rows, "dG_MMGBSA_kcal"), dt_ns=dt_ns, n_blocks=4)

    summary = {
        "cliff_tag": entry["cliff_tag"],
        "sample_id": entry["sample_id"],
        "casr_y": int(entry["casr_y"]),
        "role": entry["role"],
        "anc_cb_cos": float(entry["anc_cb_cos"]),
        "anc_strain_kcal": float(entry["anc_strain_kcal"]),
        "rep_idx": rep_idx,
        "seed": seed_i,
        "prod_ns": round(max(float(args.prod_ns), t_max), 2),
        "target_prod_ns": float(args.prod_ns),
        "dt_prod_fs": dt_prod_fs,
        "n_snaps_total": len(all_rows),
        "n_snaps_equil": len(eq_rows),
        "equil_window_ns": [float(eq_rows[0]["time_ns"]), float(eq_rows[-1]["time_ns"])],
        "bb_rmsd_mean_A": round(st_bb["mean"], 3),
        "bb_rmsd_block_sem_A": round(st_bb["block_sem"], 3),
        "pocket_rmsd_mean_A": round(st_pkt["mean"], 3),
        "pocket_rmsd_sd_A": round(st_pkt["sd"], 3),
        "pocket_rmsd_block_sem_A": round(st_pkt["block_sem"], 3),
        "lobe_open_mean_dA": round(st_lobe["mean"], 3),
        "nt_rmsd_mean_A": round(st_nt["mean"], 3),
        "nt_rmsd_sd_A": round(st_nt["sd"], 3),
        "nt_rmsd_block_sem_A": round(st_nt["block_sem"], 3),
        "hb_cooh_occ": round(_mean(eq_rows, "hb_cooh"), 3),
        "hb_nh3_occ": round(_mean(eq_rows, "hb_nh3"), 3),
        "dual_anchor_occ": round(_mean(eq_rows, "dual_anchor"), 3),
        "dE_vdw_mean_kcal": round(_mean(eq_rows, "dE_vdw_kcal"), 2),
        "dE_elec_mean_kcal": round(_mean(eq_rows, "dE_elec_kcal"), 2),
        "dG_GB_desolv_mean_kcal": round(_mean(eq_rows, "dG_GB_desolv_kcal"), 2),
        "dG_SASA_np_mean_kcal": round(_mean(eq_rows, "dG_SASA_np_kcal"), 2),
        "dG_MMGBSA_mean_kcal": round(st_dg["mean"], 2),
        "dG_MMGBSA_sd_kcal": round(st_dg["sd"], 2),
        "dG_MMGBSA_block_sem_kcal": round(st_dg["block_sem"], 2),
        "dG_MMGBSA_autocorr_sem_kcal": round(st_dg["autocorr_sem"], 2),
        "dG_MMGBSA_tau_int_ns": round(st_dg["tau_int_ns"], 3),
        "dG_MMGBSA_n_eff": round(st_dg["n_eff"], 1),
        "dG_plus_strain_kcal": round(st_dg["mean"] + float(entry["anc_strain_kcal"]), 2),
        "convergence_half_drift_dG_kcal": round(abs(_mean(eq_rows[:mid], "dG_MMGBSA_kcal") - _mean(eq_rows[mid:], "dG_MMGBSA_kcal")), 2) if mid > 0 else 0.0,
        "convergence_half_drift_pkt_A": round(abs(_mean(eq_rows[:mid], "pocket_rmsd_A") - _mean(eq_rows[mid:], "pocket_rmsd_A")), 3) if mid > 0 else 0.0,
        "convergence_half_drift_nt_A": round(abs(_mean(eq_rows[:mid], "nt_rmsd_A") - _mean(eq_rows[mid:], "nt_rmsd_A")), 3) if mid > 0 else 0.0,
        "elapsed_s": round(elapsed_s, 1),
    }

    # If this replicate has extended frames beyond the standard window (e.g., 65-100 ns long-run reference), record tail convergence too
    tail_rows = [r for r in all_rows if float(r["time_ns"]) > win_end + 1e-6]
    if len(tail_rows) >= 50:
        st_tail_dg = block_and_autocorr_stats(_vals(tail_rows, "dG_MMGBSA_kcal"), dt_ns=dt_ns, n_blocks=4)
        st_tail_pkt = block_and_autocorr_stats(_vals(tail_rows, "pocket_rmsd_A"), dt_ns=dt_ns, n_blocks=4)
        summary["extended_tail_convergence"] = {
            "tail_window_ns": [float(tail_rows[0]["time_ns"]), float(tail_rows[-1]["time_ns"])],
            "n_snaps_tail": len(tail_rows),
            "tail_pocket_rmsd_mean_A": round(st_tail_pkt["mean"], 3),
            "tail_dG_MMGBSA_mean_kcal": round(st_tail_dg["mean"], 2),
            "tail_dG_MMGBSA_block_sem_kcal": round(st_tail_dg["block_sem"], 2),
            "delta_vs_std_window_pkt_A": round(st_tail_pkt["mean"] - st_pkt["mean"], 3),
            "delta_vs_std_window_dG_kcal": round(st_tail_dg["mean"] - st_dg["mean"], 2),
        }
    return summary


def run_one_replicate(
    entry: dict,
    rep_idx: int,
    bundle_dir: Path,
    work_root: Path,
    sync_root: Path,
    args: argparse.Namespace,
    rec_pdb: app.PDBFile,
    rec_ctx_pair,
    trp_ref: dict,
    plat,
    props: dict,
) -> dict:
    tag = entry["cliff_tag"]
    sid = entry["sample_id"]
    rep_name = f"{tag}_rep{rep_idx}"
    work_dir = work_root / rep_name
    sync_dir = sync_root / rep_name
    work_dir.mkdir(parents=True, exist_ok=True)
    sync_dir.mkdir(parents=True, exist_ok=True)

    # Pull any prior state from Google Drive sync_dir into local NVMe work_dir
    if args.resume and sync_dir.resolve() != work_dir.resolve():
        sync_rep_dir(sync_dir, work_dir, include_dcd=args.save_dcd)

    summary_path = work_dir / "summary.json"
    if summary_path.exists() and not args.overwrite:
        print(f"  [skip] {rep_name} ({sid}) already completed -> {sync_dir / 'summary.json'}", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    fieldnames = [
        "snap_idx", "time_ns", "bb_rmsd_A", "pocket_rmsd_A", "lobe_open_dA", "nt_rmsd_A",
        "hb_cooh", "hb_nh3", "dual_anchor", "dE_vdw_kcal", "dE_elec_kcal",
        "dG_GB_desolv_kcal", "dG_SASA_np_kcal", "dG_MMGBSA_kcal",
    ]
    frame_csv = work_dir / "frames_metrics.csv"
    existing_rows = read_clean_frame_rows(frame_csv, fieldnames) if args.resume else []
    n_total_snaps_target = int(round((args.prod_ns * 1000.0) / args.snap_ps))
    seed_i = BASE_SEED + int(tag.split("_")[1]) * 100 + rep_idx
    dt_prod_fs = 2.0 if args.no_hmr else 4.0

    # Fast-path: trajectory already reached or exceeded --prod-ns (e.g., partial 65 ns run under 30 ns target)
    if args.resume and len(existing_rows) >= n_total_snaps_target and not args.overwrite:
        print(
            f"  [finalize] {rep_name} ({sid}) already has {len(existing_rows)}/{n_total_snaps_target} frames "
            f"({float(existing_rows[-1]['time_ns']):.1f} ns) -> writing standardized summary.json",
            flush=True,
        )
        summary = compute_rep_summary(entry, rep_idx, seed_i, existing_rows, args, dt_prod_fs, elapsed_s=0.0)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        sync_rep_dir(work_dir, sync_dir, include_dcd=False)
        return summary

    t0 = time.perf_counter()
    lig_pdb = app.PDBFile(str(bundle_dir / entry["pose_pdb"]))
    lig_xml_path = str(bundle_dir / entry["ff_xml"])
    n_idx = int(entry["n_idx"])
    ca_idx = int(entry["ca_idx"])
    cooh_idxs = [int(x) for x in entry["cooh_idxs"]]

    ff_exp = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml", lig_xml_path)
    ff_vac = app.ForceField("amber14/protein.ff14SB.xml", lig_xml_path)

    mod_comp = app.Modeller(rec_pdb.topology, rec_pdb.positions)
    mod_comp.add(lig_pdb.topology, lig_pdb.positions)
    n_rec = rec_pdb.topology.getNumAtoms()
    n_tot = mod_comp.topology.getNumAtoms()

    rec_pos_A0 = np.array([[p.x * 10.0, p.y * 10.0, p.z * 10.0] for p in rec_pdb.positions.value_in_unit(unit.nanometer)], dtype=float)
    trp_pts = np.array([v for k, v in trp_ref.items() if k != "COOH"], dtype=float)
    pocket_rids = set()
    for atom in rec_pdb.topology.atoms():
        if atom.element is not None and atom.element.atomic_number > 1:
            if float(np.min(np.linalg.norm(trp_pts - rec_pos_A0[atom.index], axis=1))) <= 5.5:
                pocket_rids.add(int(atom.residue.id))

    ca_idx_all, rec_cooh_idx, rec_nh3_idx, lb1_ca_idx, lb2_ca_idx, pocket_heavy_idx = [], [], [], [], [], []
    for atom in rec_pdb.topology.atoms():
        rid = int(atom.residue.id)
        if atom.name == "CA":
            ca_idx_all.append(atom.index)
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

    ca_ref_A = rec_pos_A0[ca_idx_all]
    pocket_ref_A = rec_pos_A0[pocket_heavy_idx]
    lobe_dist_ref_A = float(np.linalg.norm(rec_pos_A0[lb1_ca_idx].mean(axis=0) - rec_pos_A0[lb2_ca_idx].mean(axis=0)))

    solv_pdb = work_dir / "system_solvated.pdb"
    dry_pdb = work_dir / "complex_dry.pdb"
    chk_path = work_dir / "prod_checkpoint.chk"
    state_xml = work_dir / "prod_state.xml"
    dcd_path = work_dir / "prod_traj_dry.dcd"
    log_path = work_dir / "prod_log.txt"

    can_resume = args.resume and solv_pdb.exists() and (chk_path.exists() or state_xml.exists()) and len(existing_rows) > 0

    if can_resume:
        solv_loaded = app.PDBFile(str(solv_pdb))
        solv_top, solv_pos = solv_loaded.topology, solv_loaded.positions
    else:
        existing_rows = []
        mod_sol = app.Modeller(mod_comp.topology, mod_comp.positions)
        mod_sol.addSolvent(
            ff_exp, model="tip3p", padding=1.0 * unit.nanometer, boxShape="dodecahedron",
            ionicStrength=0.15 * unit.molar, neutralize=True,
        )
        solv_top, solv_pos = mod_sol.topology, mod_sol.positions

    sys_kwargs = dict(
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        ewaldErrorTolerance=0.0005,
    )
    dt_prod_fs = 2.0 if args.no_hmr else 4.0
    if not args.no_hmr:
        sys_kwargs["hydrogenMass"] = 1.5 * unit.amu
    sys_exp = ff_exp.createSystem(solv_top, **sys_kwargs)

    # Gentle tether ONLY on crystal break-point CAs so missing loops don't unravel
    break_re = mm.CustomExternalForce("0.5*k_brk*periodicdistance(x, y, z, x0, y0, z0)^2")
    break_re.addGlobalParameter("k_brk", 250.0)
    break_re.addPerParticleParameter("x0"); break_re.addPerParticleParameter("y0"); break_re.addPerParticleParameter("z0")
    for atom in solv_top.atoms():
        if atom.index < n_rec and atom.name == "CA" and int(atom.residue.id) in BREAK_RIDS:
            p = rec_pdb.positions[atom.index].value_in_unit(unit.nanometer)
            break_re.addParticle(atom.index, [p.x, p.y, p.z])
    sys_exp.addForce(break_re)

    # Equilibration-only protein CA & ligand N-term tether (k_eq=0 during production)
    eq_re = mm.CustomExternalForce("0.5*k_eq*periodicdistance(x, y, z, x0, y0, z0)^2")
    eq_re.addGlobalParameter("k_eq", 500.0)
    eq_re.addPerParticleParameter("x0"); eq_re.addPerParticleParameter("y0"); eq_re.addPerParticleParameter("z0")
    for atom in solv_top.atoms():
        if atom.index < n_rec and atom.name == "CA":
            p = rec_pdb.positions[atom.index].value_in_unit(unit.nanometer)
            eq_re.addParticle(atom.index, [p.x, p.y, p.z])
    for loc_i in sorted({n_idx, ca_idx, *cooh_idxs}):
        gi = n_rec + loc_i
        p = mod_comp.positions[gi].value_in_unit(unit.nanometer)
        eq_re.addParticle(gi, [p.x, p.y, p.z])
    sys_exp.addForce(eq_re)

    barostat = mm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 0)
    sys_exp.addForce(barostat)

    seed_i = BASE_SEED + int(tag.split("_")[1]) * 100 + rep_idx
    integ = mm.LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    integ.setRandomNumberSeed(seed_i)
    sim = app.Simulation(solv_top, sys_exp, integ, plat, props)

    snap_ps = args.snap_ps
    steps_per_snap = int(round((snap_ps * 1000.0) / dt_prod_fs))
    n_total_snaps = int(round((args.prod_ns * 1000.0) / snap_ps))
    sync_every_snaps = max(1, int(round((args.sync_every_ns * 1000.0) / snap_ps)))

    done_snaps = 0
    if can_resume:
        done_snaps = len(existing_rows)
        barostat.setFrequency(25)
        sim.context.reinitialize(preserveState=False)
        resumed_via = None
        if chk_path.exists():
            try:
                sim.loadCheckpoint(str(chk_path))
                resumed_via = "checkpoint.chk"
            except Exception as exc:
                print(f"    [info] Binary checkpoint incompatible ({exc}); falling back to portable state.xml...", flush=True)
        if resumed_via is None:
            sim.loadState(str(state_xml))
            resumed_via = "portable state.xml"
        integ.setStepSize(dt_prod_fs * unit.femtosecond)
        sim.context.setParameter("k_eq", 0.0)
        print(f"  [resume] {rep_name} ({sid}): resumed via {resumed_via} at snap {done_snaps}/{n_total_snaps} ({done_snaps*snap_ps/1000:.2f} ns)", flush=True)
    else:
        sim.context.setPositions(solv_pos)
        sim.minimizeEnergy(tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer, maxIterations=5000)
        st_min = sim.context.getState(getPositions=True)
        with solv_pdb.open("w", encoding="utf-8") as f:
            app.PDBFile.writeFile(solv_top, st_min.getPositions(), f, keepIds=True)
        with dry_pdb.open("w", encoding="utf-8") as f:
            app.PDBFile.writeFile(mod_comp.topology, st_min.getPositions()[:n_tot], f, keepIds=True)

        # Stage 1: NVT equilibration
        sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, seed_i)
        sim.step(int(round(args.equil_nvt_ps * 500)))

        # Stage 2: NPT equilibration (first half k_eq=200, second half k_eq=0)
        barostat.setFrequency(25)
        sim.context.reinitialize(preserveState=True)
        sim.context.setParameter("k_eq", 200.0)
        half_npt = int(round((args.equil_npt_ps * 0.5) * 500))
        sim.step(half_npt)
        sim.context.setParameter("k_eq", 0.0)
        sim.step(half_npt)

        integ.setStepSize(dt_prod_fs * unit.femtosecond)
        sim.saveCheckpoint(str(chk_path))
        sim.saveState(str(state_xml))
        sync_rep_dir(work_dir, sync_dir, include_dcd=False)
        print(f"  [equil done] {rep_name} ({sid}): {solv_top.getNumAtoms()} atoms, NVT {args.equil_nvt_ps} ps + NPT {args.equil_npt_ps} ps in {time.perf_counter()-t0:.1f}s -> starting {args.prod_ns} ns prod...", flush=True)

    # Rewrite clean CSV header/rows before appending
    with frame_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing_rows)

    sim.reporters = [
        app.StateDataReporter(
            str(log_path), steps_per_snap, step=True, time=True, potentialEnergy=True,
            temperature=True, density=True, speed=True, append=(done_snaps > 0),
        ),
    ]
    if args.save_dcd:
        sim.reporters.append(
            app.DCDReporter(
                str(dcd_path), steps_per_snap,
                append=(done_snaps > 0 and dcd_path.exists()),
                enforcePeriodicBox=False,
                atomSubset=list(range(n_tot)),
            )
        )

    ctx_c_full, ctx_c_vdw = build_4comp_gbsa_contexts(ff_vac, mod_comp.topology, plat, props)
    ctx_l_full, ctx_l_vdw = build_4comp_gbsa_contexts(ff_vac, lig_pdb.topology, plat, props)
    ctx_r_full, ctx_r_vdw = rec_ctx_pair

    all_rows = list(existing_rows)
    f_csv = frame_csv.open("a", encoding="utf-8", newline="")
    writer = csv.DictWriter(f_csv, fieldnames=fieldnames)
    t_prod_start = time.perf_counter()
    snaps_run_now = 0

    try:
        for s_idx in range(done_snaps + 1, n_total_snaps + 1):
            sim.step(steps_per_snap)
            snaps_run_now += 1
            st = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
            pos_nm = st.getPositions(asNumpy=True)
            pos_A = pos_nm.value_in_unit(unit.angstrom)

            R_al, t_al = kabsch_align(pos_A[ca_idx_all], ca_ref_A)
            pos_al = pos_A[:n_tot] @ R_al.T + t_al

            bb_rmsd = float(np.sqrt(np.mean(np.sum((pos_al[ca_idx_all] - ca_ref_A) ** 2, axis=1))))
            pkt_rmsd = float(np.sqrt(np.mean(np.sum((pos_al[pocket_heavy_idx] - pocket_ref_A) ** 2, axis=1))))
            lobe_cur = float(np.linalg.norm(pos_al[lb1_ca_idx].mean(axis=0) - pos_al[lb2_ca_idx].mean(axis=0)))
            lobe_dA = lobe_cur - lobe_dist_ref_A

            p_n = pos_al[n_rec + n_idx]
            p_ca = pos_al[n_rec + ca_idx]
            p_co = np.mean(pos_al[[n_rec + ci for ci in cooh_idxs]], axis=0)
            nt_rmsd = math.sqrt((np.sum((p_n - trp_ref["N"]) ** 2) + np.sum((p_ca - trp_ref["CA"]) ** 2) + np.sum((p_co - trp_ref["COOH"]) ** 2)) / 3.0)

            co_pts = pos_al[[n_rec + ci for ci in cooh_idxs]]
            d_co = float(np.min(np.linalg.norm(co_pts[:, None, :] - pos_al[rec_cooh_idx][None, :, :], axis=2)))
            d_nh = float(np.min(np.linalg.norm(pos_al[rec_nh3_idx] - p_n, axis=1)))
            ok_co = int(d_co <= 3.5)
            ok_nh = int(d_nh <= 3.5)
            dual_ok = int(ok_co and ok_nh and nt_rmsd <= 2.0)

            cv, ce, cg, cs = eval_4comp(ctx_c_full, ctx_c_vdw, pos_nm[:n_tot])
            rv, re_, rg, rs = eval_4comp(ctx_r_full, ctx_r_vdw, pos_nm[:n_rec])
            lv, le_, lg, ls = eval_4comp(ctx_l_full, ctx_l_vdw, pos_nm[n_rec:n_tot])
            dv, de, dg, ds = cv - rv - lv, ce - re_ - le_, cg - rg - lg, cs - rs - ls
            dg_tot = dv + de + dg + ds

            rec_row = {
                "snap_idx": s_idx,
                "time_ns": round(s_idx * snap_ps / 1000.0, 4),
                "bb_rmsd_A": round(bb_rmsd, 4),
                "pocket_rmsd_A": round(pkt_rmsd, 4),
                "lobe_open_dA": round(lobe_dA, 4),
                "nt_rmsd_A": round(nt_rmsd, 4),
                "hb_cooh": ok_co,
                "hb_nh3": ok_nh,
                "dual_anchor": dual_ok,
                "dE_vdw_kcal": round(dv, 3),
                "dE_elec_kcal": round(de, 3),
                "dG_GB_desolv_kcal": round(dg, 3),
                "dG_SASA_np_kcal": round(ds, 3),
                "dG_MMGBSA_kcal": round(dg_tot, 3),
            }
            writer.writerow(rec_row)
            all_rows.append(rec_row)

            if (s_idx % sync_every_snaps == 0) or (s_idx == n_total_snaps):
                f_csv.flush()
                sim.saveCheckpoint(str(chk_path))
                sim.saveState(str(state_xml))
                sync_rep_dir(work_dir, sync_dir, include_dcd=args.save_dcd)
                elapsed_prod = max(0.1, time.perf_counter() - t_prod_start)
                ns_day = ((snaps_run_now * snap_ps / 1000.0) / (elapsed_prod / 86400.0))
                print(
                    f"    [{rep_name}] {rec_row['time_ns']:6.2f}/{args.prod_ns:.1f} ns ({ns_day:5.0f} ns/d) | "
                    f"bb={bb_rmsd:.2f}A pkt={pkt_rmsd:.2f}A nt={nt_rmsd:.2f}A dG={dg_tot:+.1f} kcal/mol [synced]",
                    flush=True,
                )
    finally:
        f_csv.close()
        del ctx_c_full, ctx_c_vdw, ctx_l_full, ctx_l_vdw, sim

    summary = compute_rep_summary(entry, rep_idx, seed_i, all_rows, args, dt_prod_fs, elapsed_s=time.perf_counter() - t0)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sync_rep_dir(work_dir, sync_dir, include_dcd=args.save_dcd)
    return summary


def aggregate_and_plot(
    manifest: list[dict],
    sync_root: Path,
    extra_sync_dirs: list[Path] | None = None,
    args: argparse.Namespace | None = None,
):
    """Aggregate all completed replicates across sync_root (+ optional extra_sync_dirs),
    using the standardized burnin..burnin+window (default 10-30 ns) block-averaged metrics,
    plot multi-peptide stability/energy figure, and export paper zip.
    """
    search_roots = [sync_root] + [p for p in (extra_sync_dirs or []) if p.exists() and p.resolve() != sync_root.resolve()]
    fieldnames = [
        "snap_idx", "time_ns", "bb_rmsd_A", "pocket_rmsd_A", "lobe_open_dA", "nt_rmsd_A",
        "hb_cooh", "hb_nh3", "dual_anchor", "dE_vdw_kcal", "dE_elec_kcal",
        "dG_GB_desolv_kcal", "dG_SASA_np_kcal", "dG_MMGBSA_kcal",
    ]

    by_tag = {}
    for entry in manifest:
        tag = entry["cliff_tag"]
        rep_best: dict[str, tuple[Path, dict, int]] = {}
        for root in search_roots:
            for rep_dir in sorted(root.glob(f"{tag}_rep*")):
                sp = rep_dir / "summary.json"
                fcsv = rep_dir / "frames_metrics.csv"
                rows = read_clean_frame_rows(fcsv, fieldnames) if fcsv.exists() else []
                n_fr = len(rows)
                # Recompute standardized 10-30 ns block-averaged summary directly from frames_metrics.csv when available
                rec_sum = None
                if args is not None and n_fr >= int(round((args.prod_ns * 1000.0) / args.snap_ps)):
                    rep_idx = int(rep_dir.name.split("_rep")[-1])
                    seed_i = BASE_SEED + int(tag.split("_")[1]) * 100 + rep_idx
                    prev = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
                    rec_sum = compute_rep_summary(
                        entry, rep_idx, seed_i, rows, args,
                        dt_prod_fs=float(prev.get("dt_prod_fs", 4.0)),
                        elapsed_s=float(prev.get("elapsed_s", 0.0)),
                    )
                elif sp.exists():
                    rec_sum = json.loads(sp.read_text(encoding="utf-8"))
                if rec_sum is not None:
                    prev_best = rep_best.get(rep_dir.name)
                    if prev_best is None or n_fr > prev_best[2]:
                        rep_best[rep_dir.name] = (rep_dir, rec_sum, n_fr)
        if rep_best:
            reps = [(d, s) for _, (d, s, _) in sorted(rep_best.items())]
            by_tag[tag] = (entry, reps)

    if not by_tag:
        print("[analyze] No completed replicates found yet.")
        return

    agg = {}
    csv_rows = []
    for tag, (entry, reps_tuples) in by_tag.items():
        reps = [r for _, r in reps_tuples]
        def _ms(key):
            vals = [float(x[key]) for x in reps]
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            sem_v = sd_v / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            return round(mean_v, 3), round(sd_v, 3), round(sem_v, 3)

        bb_m, bb_s, _ = _ms("bb_rmsd_mean_A")
        pk_m, pk_s, pk_rsem = _ms("pocket_rmsd_mean_A")
        nt_m, nt_s, nt_rsem = _ms("nt_rmsd_mean_A")
        du_m, du_s, _ = _ms("dual_anchor_occ")
        dg_m, dg_s, dg_rsem = _ms("dG_MMGBSA_mean_kcal")
        dgs_m, dgs_s, dgs_rsem = _ms("dG_plus_strain_kcal")
        dg_blk_sem = round(float(np.mean([float(x.get("dG_MMGBSA_block_sem_kcal", 0.0)) for x in reps])), 2)
        pk_blk_sem = round(float(np.mean([float(x.get("pocket_rmsd_block_sem_A", 0.0)) for x in reps])), 3)
        dr_dg = round(float(np.mean([float(x["convergence_half_drift_dG_kcal"]) for x in reps])), 2)
        dr_pk = round(float(np.mean([float(x["convergence_half_drift_pkt_A"]) for x in reps])), 3)

        agg[tag] = {
            "sample_id": entry["sample_id"],
            "casr_y": entry["casr_y"],
            "role": entry["role"],
            "n_reps": len(reps),
            "equil_window_ns": reps[0]["equil_window_ns"],
            "bb_rmsd_A": f"{bb_m:.2f} ± {bb_s:.2f}",
            "pocket_rmsd_A": f"{pk_m:.3f} ± {pk_s:.3f} (blk SEM {pk_blk_sem:.3f})",
            "nt_rmsd_A": f"{nt_m:.3f} ± {nt_s:.3f}",
            "dual_anchor_occ": f"{du_m:.3f} ± {du_s:.3f}",
            "dG_MMGBSA_kcal": f"{dg_m:.2f} ± {dg_s:.2f} (blk SEM {dg_blk_sem:.2f})",
            "dG_plus_strain_kcal": f"{dgs_m:.2f} ± {dgs_s:.2f}",
            "mean_half_drift_dG_kcal": dr_dg,
            "mean_half_drift_pkt_A": dr_pk,
            "replicates": reps,
        }
        csv_rows.append({
            "cliff_tag": tag,
            "sample_id": entry["sample_id"],
            "casr_y": entry["casr_y"],
            "role": entry["role"],
            "anc_cb_cos": entry["anc_cb_cos"],
            "anc_strain_kcal": entry["anc_strain_kcal"],
            "n_reps": len(reps),
            "equil_win_start_ns": reps[0]["equil_window_ns"][0],
            "equil_win_end_ns": reps[0]["equil_window_ns"][1],
            "pocket_rmsd_mean_A": pk_m,
            "pocket_rmsd_rep_sd_A": pk_s,
            "pocket_rmsd_block_sem_A": pk_blk_sem,
            "nt_rmsd_mean_A": nt_m,
            "nt_rmsd_rep_sd_A": nt_s,
            "dual_anchor_occ_mean": du_m,
            "dual_anchor_occ_sd": du_s,
            "dG_MMGBSA_mean_kcal": round(dg_m, 2),
            "dG_MMGBSA_rep_sd_kcal": round(dg_s, 2),
            "dG_MMGBSA_rep_sem_kcal": round(dg_rsem, 2),
            "dG_MMGBSA_block_sem_kcal": dg_blk_sem,
            "dG_plus_strain_mean_kcal": round(dgs_m, 2),
            "dG_plus_strain_rep_sd_kcal": round(dgs_s, 2),
            "half_drift_dG_kcal": dr_dg,
            "half_drift_pkt_A": dr_pk,
        })

    out_json = sync_root / "long_md_aggregate_summary.json"
    out_csv = sync_root / "long_md_summary_table.csv"
    out_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    # 3-panel publication convergence & stability figure (scales cleanly from 1 to 28 peptides)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, max(4.8, 0.28 * len(by_tag) + 2.8)), dpi=200)
    win_hi = float(args.burnin_ns + args.analysis_window_ns) if args is not None else 30.0
    win_lo = float(args.burnin_ns) if args is not None else 10.0

    # Group curves by Active vs Inactive when > 6 peptides, else plot each peptide individually
    group_mode = len(by_tag) > 6
    if group_mode:
        for cls_y, col, lbl in [(1, "#15803d", "Active Cohort"), (0, "#dc2626", "2D-FP Inactive Cliff Cohort")]:
            t_series, pk_mat, nt_mat = None, [], []
            for tag, (entry, reps_tuples) in by_tag.items():
                if int(entry["casr_y"]) != cls_y:
                    continue
                for rep_dir, _ in reps_tuples:
                    fcsv = rep_dir / "frames_metrics.csv"
                    if not fcsv.exists():
                        continue
                    rws = read_clean_frame_rows(fcsv, fieldnames)
                    rws = [r for r in rws if float(r["time_ns"]) <= win_hi + 1e-6]
                    if not rws:
                        continue
                    ts = np.array([float(r["time_ns"]) for r in rws])
                    pk = np.array([float(r["pocket_rmsd_A"]) for r in rws])
                    nt = np.array([float(r["nt_rmsd_A"]) for r in rws])
                    if t_series is None:
                        t_series = ts
                    n_min = min(len(t_series), len(ts))
                    t_series = t_series[:n_min]
                    pk_mat.append(pk[:n_min])
                    nt_mat.append(nt[:n_min])
            if pk_mat:
                pk_arr = np.vstack([a[:len(t_series)] for a in pk_mat])
                nt_arr = np.vstack([a[:len(t_series)] for a in nt_mat])
                pm, ps = pk_arr.mean(axis=0), (pk_arr.std(axis=0, ddof=1) if len(pk_arr) > 1 else np.zeros_like(t_series))
                nm, ns = nt_arr.mean(axis=0), (nt_arr.std(axis=0, ddof=1) if len(nt_arr) > 1 else np.zeros_like(t_series))
                axes[0].plot(t_series, pm, color=col, lw=1.8, label=f"{lbl} (n={len(pk_arr)} reps)")
                axes[0].fill_between(t_series, pm - ps, pm + ps, color=col, alpha=0.16)
                axes[1].plot(t_series, nm, color=col, lw=1.8, label=f"{lbl}")
                axes[1].fill_between(t_series, nm - ns, nm + ns, color=col, alpha=0.16)
    else:
        palette = ["#15803d", "#0284c7", "#dc2626", "#d97706", "#7c3aed", "#0f766e"]
        for idx_t, (tag, (entry, reps_tuples)) in enumerate(by_tag.items()):
            col = palette[idx_t % len(palette)]
            lbl = f"{entry['sample_id']} ({'Act' if int(entry['casr_y'])==1 else 'FP'})"
            t_series, pk_mat, nt_mat = None, [], []
            for rep_dir, _ in reps_tuples:
                fcsv = rep_dir / "frames_metrics.csv"
                if not fcsv.exists():
                    continue
                rws = [r for r in read_clean_frame_rows(fcsv, fieldnames) if float(r["time_ns"]) <= win_hi + 1e-6]
                if not rws:
                    continue
                ts = np.array([float(r["time_ns"]) for r in rws])
                pk = np.array([float(r["pocket_rmsd_A"]) for r in rws])
                nt = np.array([float(r["nt_rmsd_A"]) for r in rws])
                if t_series is None:
                    t_series = ts
                n_min = min(len(t_series), len(ts))
                t_series = t_series[:n_min]
                pk_mat.append(pk[:n_min])
                nt_mat.append(nt[:n_min])
            if pk_mat:
                pk_arr = np.vstack([a[:len(t_series)] for a in pk_mat])
                nt_arr = np.vstack([a[:len(t_series)] for a in nt_mat])
                pm, ps = pk_arr.mean(axis=0), (pk_arr.std(axis=0, ddof=1) if len(pk_arr) > 1 else np.zeros_like(t_series))
                nm, ns = nt_arr.mean(axis=0), (nt_arr.std(axis=0, ddof=1) if len(nt_arr) > 1 else np.zeros_like(t_series))
                axes[0].plot(t_series, pm, color=col, lw=1.6, label=f"{lbl} (n={len(pk_arr)})")
                axes[0].fill_between(t_series, pm - ps, pm + ps, color=col, alpha=0.16)
                axes[1].plot(t_series, nm, color=col, lw=1.6, label=lbl)
                axes[1].fill_between(t_series, nm - ns, nm + ns, color=col, alpha=0.16)

    for ax_i in (axes[0], axes[1]):
        ax_i.axvspan(win_lo, win_hi, color="#14b8a6", alpha=0.10, label=f"Analysis {win_lo:.0f}–{win_hi:.0f} ns")
        ax_i.grid(alpha=0.25)
        ax_i.legend(fontsize=7.4)
    axes[0].set_xlabel("Production Time (ns)")
    axes[0].set_ylabel("VFT Pocket Heavy-Atom RMSD (Å)")
    axes[0].set_title("Multi-Replicate Pocket Stability (Mean ± SD)")
    axes[1].set_xlabel("Production Time (ns)")
    axes[1].set_ylabel("N-Terminal Anchor RMSD vs L-Trp (Å)")
    axes[1].set_title("Orthosteric Anchor Stability (Mean ± SD)")
    axes[1].axhline(2.0, color="#64748b", ls="--", lw=0.8, alpha=0.7)

    # Panel C: Horizontal bars of Last-20-ns MM-GBSA + Strain (Mean +/- Replicate SD + replicate points)
    tags_ord = sorted(by_tag.keys(), key=lambda t: (-int(by_tag[t][0]["casr_y"]), float(np.mean([r["dG_plus_strain_kcal"] for _, r in by_tag[t][1]]))))
    y_pos = np.arange(len(tags_ord))
    means = [float(np.mean([r["dG_plus_strain_kcal"] for _, r in by_tag[t][1]])) for t in tags_ord]
    sds = [float(np.std([r["dG_plus_strain_kcal"] for _, r in by_tag[t][1]], ddof=1)) if len(by_tag[t][1]) > 1 else 0.0 for t in tags_ord]
    cols = ["#15803d" if int(by_tag[t][0]["casr_y"]) == 1 else "#dc2626" for t in tags_ord]
    lbls = [f"{by_tag[t][0]['sample_id']} (n={len(by_tag[t][1])})" for t in tags_ord]
    axes[2].barh(y_pos, means, xerr=sds, capsize=3, color=cols, alpha=0.82, edgecolor="k", lw=0.5)
    for yi, t in enumerate(tags_ord):
        pts = [r["dG_plus_strain_kcal"] for _, r in by_tag[t][1]]
        axes[2].scatter(pts, [yi] * len(pts), color="white", edgecolors="k", s=22, zorder=5)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(lbls, fontsize=7.5)
    axes[2].set_xlabel(f"Last-20-ns ({win_lo:.0f}–{win_hi:.0f} ns) ΔG_MM-GBSA + E_strain (kcal/mol)")
    axes[2].set_title("Multi-Replicate Energy (Mean ± SD, Lower = Better)")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    out_png = sync_root / "long_md_30ns_evaluation.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    zip_path = sync_root / "kokumi_md_results_for_paper.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in (out_json, out_csv, out_png):
            if p.exists():
                zf.write(p, p.name)
        for tag, (_, reps_tuples) in by_tag.items():
            for rep_dir, _ in reps_tuples:
                for fn in ("summary.json", "frames_metrics.csv", "prod_log.txt"):
                    fp = rep_dir / fn
                    if fp.exists():
                        zf.write(fp, f"{rep_dir.name}/{fn}")
    print(f"\n[analyze] Saved summary JSON/CSV/PNG ({len(by_tag)} peptides) and paper zip -> {zip_path}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Optimized 30 ns x 3 replicates OpenMM MD runner (HMR 4 fs, last-20-ns block SEM)")
    ap.add_argument("--bundle-dir", type=Path, default=Path(__file__).resolve().parent, help="Directory with manifest.json, prepared/, ligands/")
    ap.add_argument("--work-dir", type=Path, default=Path("/content/kokumi_md_work"), help="Fast local SSD directory")
    ap.add_argument("--sync-dir", type=Path, default=Path("/content/drive/MyDrive/kokumi_md_100ns/outputs"), help="Persistent output directory")
    ap.add_argument("--extra-sync-dirs", nargs="*", type=Path, default=[], help="Additional output dirs to merge during aggregation")
    ap.add_argument("--tags", nargs="+", default=["cliff_18", "cliff_01", "cliff_07", "cliff_04"], help="Peptide tags to run")
    ap.add_argument("--rep-ids", nargs="+", type=int, default=[1, 2, 3], help="Replicate indices (default: 1 2 3)")
    ap.add_argument("--prod-ns", type=float, default=30.0, help="Production NPT length per replicate in ns (default: 30.0 = 10 ns burn-in + 20 ns analysis)")
    ap.add_argument("--burnin-ns", type=float, default=10.0, help="Initial production burn-in discarded before analysis in ns (default: 10.0)")
    ap.add_argument("--analysis-window-ns", type=float, default=20.0, help="Standardized block-averaged analysis window length in ns (default: 20.0 -> 10-30 ns)")
    ap.add_argument("--snap-ps", type=float, default=100.0, help="Snapshot & MM-GBSA sampling interval (ps)")
    ap.add_argument("--sync-every-ns", type=float, default=1.0, help="Sync checkpoints & metrics every N ns")
    ap.add_argument("--equil-nvt-ps", type=float, default=100.0, help="NVT equilibration (ps)")
    ap.add_argument("--equil-npt-ps", type=float, default=500.0, help="NPT equilibration (ps)")
    ap.add_argument("--equil-frac", type=float, default=1.0 / 3.0, help="Fallback burn-in fraction if trajectory is shorter than burnin-ns")
    ap.add_argument("--no-hmr", action="store_true", help="Disable 4 fs HMR and use standard 2 fs timestep")
    ap.add_argument("--no-dcd", dest="save_dcd", action="store_false", default=True, help="Skip writing DCD trajectories to save disk space")
    ap.add_argument("--platform", default=None, help="OpenMM platform override (CUDA / OpenCL / CPU)")
    ap.add_argument("--resume", action="store_true", default=True, help="Resume from checkpoint/state.xml (default: True)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite completed summary.json")
    ap.add_argument("--analyze-only", action="store_true", help="Only aggregate existing results and redraw figure")
    args = ap.parse_args()

    manifest = json.loads((args.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    by_tag = {e["cliff_tag"]: e for e in manifest}
    args.sync_dir.mkdir(parents=True, exist_ok=True)

    if args.analyze_only:
        aggregate_and_plot(manifest, args.sync_dir, extra_sync_dirs=args.extra_sync_dirs, args=args)
        return

    args.work_dir.mkdir(parents=True, exist_ok=True)
    plat, props = select_best_platform(args.platform)
    print(
        f"OpenMM {mm.__version__} | Platform={plat.getName()} {props} | tags={args.tags} | reps={args.rep_ids} | "
        f"{args.prod_ns} ns (analysis {args.burnin_ns:.0f}-{args.burnin_ns+args.analysis_window_ns:.0f} ns, 4-block SEM) @ dt={2 if args.no_hmr else 4} fs",
        flush=True,
    )

    rec_pdb = app.PDBFile(str(args.bundle_dir / "prepared" / "5K5S_vft_clean_ph74.pdb"))
    trp_ref = load_trp_5k5s(args.bundle_dir / "prepared" / "native_5K5S_TRP.pdb")
    ff_rec_only = app.ForceField("amber14/protein.ff14SB.xml")
    rec_ctx_pair = build_4comp_gbsa_contexts(ff_rec_only, rec_pdb.topology, plat, props)

    try:
        for tag in args.tags:
            entry = by_tag[tag]
            for rep_idx in args.rep_ids:
                run_one_replicate(entry, rep_idx, args.bundle_dir, args.work_dir, args.sync_dir, args, rec_pdb, rec_ctx_pair, trp_ref, plat, props)
    finally:
        del rec_ctx_pair

    aggregate_and_plot(manifest, args.sync_dir, extra_sync_dirs=args.extra_sync_dirs, args=args)


if __name__ == "__main__":
    main()
