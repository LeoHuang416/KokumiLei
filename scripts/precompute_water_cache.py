"""Precompute gzip-compressed Stage B Explicit-Water MD trajectory & dodecahedron solvent box caches.

Usage:
    # Default: 6 curated cliff showcase peptides (~6-7 min on GTX 1660 Ti)
    py -3.14 scripts/precompute_water_cache.py

    # Specific tags:
    py -3.14 scripts/precompute_water_cache.py --tags cliff_18 cliff_01

    # Full 28-peptide P1.5 cliff cohort (~30-35 min on GTX 1660 Ti):
    py -3.14 scripts/precompute_water_cache.py --all
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.structure3d import (  # noqa: E402
    CLIFF_POSES_DIR,
    CURATED_WATER_CLIFFS,
    MD_WATER_CACHE_DIR,
    detect_capabilities,
    get_3d_library,
    run_stage_b_gpu_md,
    save_water_cache,
)


def precompute_one(cliff_tag: str, force: bool = False) -> Path:
    out_path = MD_WATER_CACHE_DIR / f"{cliff_tag}.json.gz"
    if out_path.is_file() and not force:
        kb = out_path.stat().st_size / 1024.0
        print(f"[SKIP] {cliff_tag}: already cached ({kb:.1f} KB) -> {out_path.name}", flush=True)
        return out_path

    lib = get_3d_library()
    rec = lib.p15_by_tag.get(cliff_tag)
    if rec is None:
        raise ValueError(f"Unknown cliff_tag: {cliff_tag}")

    sdf_path = CLIFF_POSES_DIR / f"5K5S_VFT_TRP_{cliff_tag}.sdf"
    if not sdf_path.is_file():
        raise FileNotFoundError(f"Missing Stage A anchored pose: {sdf_path}")

    stage_a_stub = {
        "source": "precomputed_stage_a",
        "label": f"{rec['sample_id']} ({rec['residues']})",
        "smiles": rec["smiles"],
        "anchor_found": True,
        "anchor_type": rec["anchor_type"],
        "stage_a": {
            "ens_cb_cos": rec["anc_cb_cos"],
            "ens_strain_kcal": rec["anc_strain_kcal"],
            "ens_clash_pen": None,
            "ens_local_vina": rec["anc_vina"],
        },
        "ligand_sdf": sdf_path.read_text(encoding="utf-8"),
        "receptor_pocket_pdb": lib.pocket_pdb_5k5s,
        "native_trp_pdb": lib.native_trp_5k5s,
        "elapsed_s": 0.0,
    }

    seed = 20261212 + int(cliff_tag.split("_")[1])
    t0 = time.perf_counter()
    res = run_stage_b_gpu_md(stage_a_stub, seed=seed)
    ew = res["explicit_water"]
    saved = save_water_cache(cliff_tag, ew, res["receptor_pocket_pdb"], res["ligand_sdf"])
    kb = saved.stat().st_size / 1024.0

    sb = res["stage_b"]
    box = ew["solvent_box"]
    max_bridges = max(fr["metrics"]["bridge_waters"] for fr in ew["frames"])
    mean_shell = sum(fr["metrics"]["shell_waters_8A"] for fr in ew["frames"]) / max(1, len(ew["frames"]))
    assert "SER A 147" in res["receptor_pocket_pdb"], "Unexpected PDB formatting for SER A 147"

    print(
        f"[DONE] {cliff_tag} ({rec['sample_id']:10s}) | {time.perf_counter() - t0:5.1f}s | {kb:6.1f} KB gz | "
        f"frames={ew['n_frames']} | H2O(3.5A)={sb['md_pocket_waters_35A']:.2f} shell8A={mean_shell:.1f} maxBridge={max_bridges} | "
        f"box={box['n_waters_total']} HOH + {box['n_na']}Na/{box['n_cl']}Cl | "
        f"pktRMSD={sb['md_pocket_rmsd_A']:.3f}A ntFinal={sb['md_nt_rmsd_final']:.3f}A",
        flush=True,
    )
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute explicit-water MD caches for KokumiLei.")
    parser.add_argument("--tags", nargs="*", default=None, help="Specific cliff_tags to compute.")
    parser.add_argument("--all", action="store_true", help="Compute all 28 P1.5 cliff peptides.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing .json.gz cache files.")
    args = parser.parse_args()

    caps = detect_capabilities()
    if not caps["stage_b_gpu_md"]:
        raise RuntimeError(f"GPU OpenMM Stage B MD unavailable: {caps['md_status_note']}")

    lib = get_3d_library()
    if args.all:
        tags = [r["cliff_tag"] for r in lib.p15_rows]
    elif args.tags:
        tags = list(args.tags)
    else:
        tags = list(CURATED_WATER_CLIFFS)

    print(f"GPU ready: {caps['gpu_name']} | Precomputing {len(tags)} explicit-water MD caches -> {MD_WATER_CACHE_DIR}", flush=True)
    t_all = time.perf_counter()
    for i, tag in enumerate(tags, start=1):
        print(f"--- [{i}/{len(tags)}] {tag} ---", flush=True)
        precompute_one(tag, force=args.force)

    total_kb = sum(p.stat().st_size for p in MD_WATER_CACHE_DIR.glob("*.json.gz")) / 1024.0
    print(f"\nALL {len(tags)} CACHES READY in {time.perf_counter() - t_all:.1f}s (total cache size: {total_kb:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
