"""KokumiLei CLI single & batch prediction script (2D Dual-Track + Calibrated 3-Tier 3D/30ns MD Filter).

Examples:
    # Fast 2D Dual-Track prediction (backward compatible)
    python predict_cli.py --seq "γ-EVG"
    python predict_cli.py --seq "EEEY" --gamma 1,2,3
    python predict_cli.py --input data/sample_batch.csv --output predictions.xlsx

    # Dual-Track 2D + Layer-2 Stage A 3D Physical Filter (zero GPU, auto-hits 28-peptide 30nsx3 cache)
    python predict_cli.py --seq "γ-EVG" --with-3d
    python predict_cli.py --input data/sample_batch.csv --with-3d --profile balanced --output screened_3tier.xlsx

    # Attach already-computed 30ns x 3 MD results (run_colab_long_md.py dir / CSV / JSON) for Layer-3 verdict
    python predict_cli.py --input candidates.csv --with-3d --md30-source path/to/outputs_rtx4070 --output final_3tier.xlsx

    # Export a ready-to-run WSL2 / Colab / Cloud GPU 30ns x 3 bundle without tying up local GPU
    python predict_cli.py --input candidates.csv --with-3d --export-md30-bundle ./md30_bundle_out

    # Opt-in local GPU 30ns x 3 MD execution (explicitly off by default due to multi-hour runtime)
    python predict_cli.py --seq "γ-EVC" --with-3d --run-md30 --md30-out-dir ./md30_local_run
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

from core.batch_io import (
    export_results_csv,
    export_results_xlsx,
    parse_batch_bytes,
    run_batch_predictions,
)
from core.predictor import get_predictor
from core.structure3d import (
    MD30_PROFILES,
    canonicalize_smiles_3d,
    evaluate_four_lights,
    evaluate_matched_pair_delta,
    get_3d_library,
    load_md30_records,
    lookup_cached_3d,
    prepare_md30_bundle,
    run_local_md30_for_peptide,
    run_stage_a_filter,
    run_stage_b_gpu_md,
)


def _index_md30_external(source_path: Path | None) -> dict[str, dict[str, Any]]:
    if source_path is None:
        return {}
    recs = load_md30_records(source_path)
    idx: dict[str, dict[str, Any]] = {}
    for r in recs:
        for k in (r.get("sample_id"), r.get("cliff_tag")):
            if k:
                idx[str(k).strip().lower()] = r
        smi = r.get("smiles")
        if smi:
            can = canonicalize_smiles_3d(smi)
            if can:
                idx[f"smi::{can}"] = r
    return idx


def _match_external_md30(ext_idx: dict[str, dict[str, Any]], row_2d: dict[str, Any]) -> dict[str, Any] | None:
    if not ext_idx:
        return None
    s = row_2d.get("structure") or {}
    smi = s.get("isomeric_smiles") or ""
    can = canonicalize_smiles_3d(smi) if smi else None
    if can and f"smi::{can}" in ext_idx:
        return ext_idx[f"smi::{can}"]
    for cand_key in (
        row_2d.get("query_id"),
        s.get("compact_label"),
        s.get("residues"),
    ):
        if cand_key:
            hit = ext_idx.get(str(cand_key).strip().lower())
            if hit is not None:
                return hit
    return None


def _attach_3d_for_row(
    row_2d: dict[str, Any],
    ext_md30_idx: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    md30_run_budget: list[int],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Attach Layer 2 (Stage A / optional 24ps) + Layer 3 (30ns x 3) verdict to a 2D prediction dict."""
    s = row_2d["structure"]
    ta = row_2d["track_a"]
    smi = s["isomeric_smiles"]
    label = s.get("compact_label") or row_2d.get("query_id") or "Query"
    res_len = int(s.get("residue_len") or 3)
    lib = get_3d_library()

    res_3d: dict[str, Any] | None = None
    if not args.no_precomputed:
        res_3d = lookup_cached_3d(
            smi,
            stage="stage_b_md" if args.stage_b_24ps else "stage_a",
            n_confs=args.n_confs,
            use_vina=args.use_vina,
            prefer_precomputed=True,
        )

    if res_3d is None:
        res_3d = run_stage_a_filter(
            smi,
            label=label,
            n_confs=args.n_confs,
            use_vina=args.use_vina,
        )
        if args.stage_b_24ps and res_3d.get("anchor_found"):
            res_3d = run_stage_b_gpu_md(res_3d)
    elif args.stage_b_24ps and res_3d.get("stage_b") is None and res_3d.get("anchor_found"):
        res_3d = run_stage_b_gpu_md(res_3d)

    # Resolve 30 ns x 3 MD metrics: external --md30-source > precomputed 28-peptide library > opt-in --run-md30
    md30_dict = _match_external_md30(ext_md30_idx, row_2d)
    md30_origin = "external_md30_source" if md30_dict is not None else None
    if md30_dict is None and res_3d.get("md30") is not None:
        md30_dict = res_3d["md30"]
        md30_origin = "precomputed_all28_30nsx3"

    # Opt-in local GPU 30ns x 3 MD (strictly gated by --run-md30 and --md30-top-k budget)
    if (
        md30_dict is None
        and args.run_md30
        and res_3d.get("anchor_found")
        and md30_run_budget[0] > 0
    ):
        qid = str(row_2d.get("query_id") or label)
        print(
            f"[MD30 Opt-In] Launching local GPU {args.md30_ns:g} ns x {args.md30_reps} reps for {qid} ({label}) "
            f"-> {args.md30_out_dir} (note: full 30 ns x 3 may take several hours per peptide)...",
            file=sys.stderr,
        )
        md30_dict = run_local_md30_for_peptide(
            res_3d,
            out_dir=args.md30_out_dir / f"{qid}",
            query_id=qid,
            prod_ns=args.md30_ns,
            n_reps=args.md30_reps,
        )
        md30_origin = f"live_local_md_{args.md30_ns:g}ns_x{args.md30_reps}"
        md30_run_budget[0] -= 1

    sa = res_3d.get("stage_a") or {}
    sb = res_3d.get("stage_b") or {}
    # When ingesting an external 30ns MD summary that already records the MD-seeded pose's
    # anc_cb_cos / anc_strain_kcal, prefer those for 100% consistency with md30 dG_plus_strain.
    if md30_origin == "external_md30_source" and md30_dict is not None:
        anc_cb = md30_dict.get("anc_cb_cos") if md30_dict.get("anc_cb_cos") is not None else sa.get("ens_cb_cos")
        anc_st = md30_dict.get("anc_strain_kcal") if md30_dict.get("anc_strain_kcal") is not None else sa.get("ens_strain_kcal")
    else:
        anc_cb = sa.get("ens_cb_cos")
        anc_st = sa.get("ens_strain_kcal")
    pkt_24 = sb.get("md_pocket_rmsd_A") if sb else None
    nt_24 = sb.get("md_nt_rmsd_final") if sb else None
    anchor_type = res_3d.get("anchor_type") or "gamma_zwitterion"

    pair_delta = None
    if md30_dict is not None:
        ref_name, ref_md30 = lib.get_reference_md30(args.ref_peptide, residue_len=res_len)
        pair_delta = evaluate_matched_pair_delta(
            md30_dict,
            ref_md30_raw=ref_md30,
            ref_name=ref_name,
            cand_name=str(res_3d.get("sample_id") or label),
        )

    verdict = evaluate_four_lights(
        anc_cb,
        anc_st,
        pkt_24,
        nt_24,
        anchor_type=anchor_type,
        md30=md30_dict,
        pair_delta=pair_delta,
        track_a_prob=ta.get("casr_prob"),
        ad_light=ta.get("ad_light"),
        profile=args.profile,
        strict_sar_parent=args.strict_sar_parent,
    )

    # Compact JSON-safe 3D block (omit heavy PDB/SDF/explicit-water blobs from CLI output)
    p3d = {
        "source": res_3d.get("source"),
        "md30_origin": md30_origin,
        "anchor_found": bool(res_3d.get("anchor_found")),
        "anchor_type": anchor_type,
        "stage_a": {
            "anc_cb_cos": anc_cb,
            "anc_strain_kcal": anc_st,
            "ens_local_vina": sa.get("ens_local_vina"),
        },
        "stage_b_24ps": (
            {
                "md_pocket_rmsd_A": pkt_24,
                "md_nt_rmsd_final": nt_24,
                "dG_MMGBSA_kcal": sb.get("dG_MMGBSA_kcal"),
                "dG_MMGBSA_plus_strain": sb.get("dG_MMGBSA_plus_strain"),
            }
            if sb
            else None
        ),
        "md30": verdict["three_tier"]["layer3_md30"]["metrics"] if verdict["three_tier"]["layer3_md30"] else None,
        "pair_delta": pair_delta,
        "verdict": {
            "final_light": verdict["final_light"],
            "verdict_code": verdict["verdict_code"],
            "decision_layer": verdict["decision_layer"],
            "action": verdict["action"],
            "profile": verdict["profile"],
            "comp2": verdict["comp2"],
            "comp2_light": verdict["comp2_light"],
            "comp3": verdict["comp3"],
            "comp3_light": verdict["comp3_light"],
            "cascade_comp3_pass": verdict["cascade_comp3_pass"],
            "comp30_full": verdict["comp30_full"],
            "comp30_pure": verdict["comp30_pure"],
            "qc_pass": verdict["qc_pass"],
            "qc_flags": verdict["qc_flags"],
            "sar_cliff_level": verdict["sar_cliff_level"],
            "rescued_by_md30": verdict["rescued_by_md30"],
            "caught_by_md30": verdict["caught_by_md30"],
            "red_reasons": (verdict["three_tier"]["layer3_md30"] or {}).get("red_reasons", []),
            "amber_reasons": (verdict["three_tier"]["layer3_md30"] or {}).get("amber_reasons", []),
            "recommendation_zh": verdict["recommendation_zh"],
            "recommendation_en": verdict["recommendation_en"],
        },
    }
    enriched = dict(row_2d)
    enriched["structure_3d"] = p3d
    return enriched, res_3d


_COMBINED_COLS = [
    ("query_id", "Query ID"),
    ("compact_label", "Peptide"),
    ("isomeric_smiles", "Isomeric SMILES"),
    ("tier_2d", "2D Dual-Track Tier"),
    ("casr_prob", "Track A CaSR Prob"),
    ("ad_light", "Track A AD"),
    ("pred_pec50", "Pred pEC50"),
    ("track_b_stratum", "Track B Stratum"),
    ("track_b_top_pct", "Track B Top%"),
    ("decision_layer", "3D Decision Layer"),
    ("final_light", "3D Final Light"),
    ("action", "3-Tier Action"),
    ("comp2", "L2 comp2 (Stage A)"),
    ("comp3", "L2 comp3 (24ps)"),
    ("anc_cb_cos", "Cbeta Cos"),
    ("anc_strain_kcal", "Strain (kcal/mol)"),
    ("md30_dual_anchor_occ", "30ns Dual Anchor"),
    ("md30_nt_rmsd_A", "30ns ntRMSD (A)"),
    ("md30_pocket_rmsd_A", "30ns Pkt RMSD (A)"),
    ("md30_lobe_open_dA", "30ns Lobe Open (A)"),
    ("md30_dG_plus_strain", "30ns dG+Strain"),
    ("comp30_full", "comp30_full"),
    ("qc_pass", "30ns QC Pass"),
    ("qc_flags", "QC Flags"),
    ("ref_parent", "SAR Parent Ref"),
    ("d_parent_dG_plus_strain", "Delta Parent dG+Str"),
    ("sar_cliff_level", "SAR Delta Flag"),
    ("recommendation_zh", "Recommendation"),
]


def _flatten_combined_row(r: dict[str, Any]) -> dict[str, Any]:
    s, ta, tb = r["structure"], r["track_a"], r["track_b"]
    p3 = r.get("structure_3d") or {}
    sa = p3.get("stage_a") or {}
    m30 = p3.get("md30") or {}
    v = p3.get("verdict") or {}
    pd_blk = p3.get("pair_delta") or {}
    dp = pd_blk.get("delta_parent") or {}
    return {
        "query_id": r.get("query_id") or s.get("compact_label"),
        "compact_label": s.get("compact_label"),
        "isomeric_smiles": s.get("isomeric_smiles"),
        "tier_2d": r.get("tier"),
        "casr_prob": ta.get("casr_prob"),
        "ad_light": ta.get("ad_light"),
        "pred_pec50": ta.get("pred_pec50"),
        "track_b_stratum": tb.get("stratum"),
        "track_b_top_pct": tb.get("top_percent"),
        "decision_layer": v.get("decision_layer"),
        "final_light": v.get("final_light"),
        "action": v.get("action"),
        "comp2": v.get("comp2"),
        "comp3": v.get("comp3"),
        "anc_cb_cos": sa.get("anc_cb_cos"),
        "anc_strain_kcal": sa.get("anc_strain_kcal"),
        "md30_dual_anchor_occ": m30.get("md30_dual_anchor_occ_mean"),
        "md30_nt_rmsd_A": m30.get("md30_nt_rmsd_mean_A"),
        "md30_pocket_rmsd_A": m30.get("md30_pocket_rmsd_mean_A"),
        "md30_lobe_open_dA": m30.get("md30_lobe_open_mean_dA"),
        "md30_dG_plus_strain": m30.get("md30_dG_plus_strain_mean_kcal"),
        "comp30_full": v.get("comp30_full"),
        "qc_pass": v.get("qc_pass"),
        "qc_flags": "; ".join(v.get("qc_flags") or []),
        "ref_parent": pd_blk.get("ref_name"),
        "d_parent_dG_plus_strain": dp.get("d_dG_plus_strain_kcal"),
        "sar_cliff_level": v.get("sar_cliff_level"),
        "recommendation_zh": v.get("recommendation_zh"),
    }


def _export_combined_csv(results: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([hdr for _, hdr in _COMBINED_COLS])
    for r in results:
        flat = _flatten_combined_row(r)
        w.writerow(["" if flat.get(k) is None else flat.get(k) for k, _ in _COMBINED_COLS])
    return buf.getvalue().encode("utf-8-sig")


def _export_combined_xlsx(results: list[dict[str, Any]]) -> bytes:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "KokumiLei_3Tier_Screening"
    hdr_fill = PatternFill("solid", fgColor="16324F")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    light_fills = {
        "green": PatternFill("solid", fgColor="DCFCE7"),
        "amber": PatternFill("solid", fgColor="FEF3C7"),
        "red": PatternFill("solid", fgColor="FEE2E2"),
        "CLIFF_SEVERE": PatternFill("solid", fgColor="FEE2E2"),
        "CLIFF_MODERATE": PatternFill("solid", fgColor="FEF3C7"),
        "QC_WARN": PatternFill("solid", fgColor="FFEDD5"),
    }

    ws.append([hdr for _, hdr in _COMBINED_COLS])
    for ci in range(1, len(_COMBINED_COLS) + 1):
        c = ws.cell(row=1, column=ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    col_idx = {k: i + 1 for i, (k, _) in enumerate(_COMBINED_COLS)}
    for ri, r in enumerate(results, start=2):
        flat = _flatten_combined_row(r)
        ws.append([flat.get(k) for k, _ in _COMBINED_COLS])
        lf = light_fills.get(str(flat.get("final_light") or ""))
        if lf:
            ws.cell(row=ri, column=col_idx["final_light"]).fill = lf
        if flat.get("qc_pass") is False:
            ws.cell(row=ri, column=col_idx["qc_pass"]).fill = light_fills["QC_WARN"]
        sf = light_fills.get(str(flat.get("sar_cliff_level") or ""))
        if sf:
            ws.cell(row=ri, column=col_idx["sar_cliff_level"]).fill = sf

    ws.freeze_panes = "C2"
    for ci, (k, hdr) in enumerate(_COMBINED_COLS, start=1):
        w = 36 if k in ("isomeric_smiles", "recommendation_zh") else (22 if len(hdr) > 16 else 14)
        ws.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KokumiLei Dual-Track 2D + Calibrated 3-Tier 3D/30ns MD Predictor CLI"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seq", help="Peptide sequence (e.g. EVG, γ-EVG, g-EEEY, EWVPVTK)")
    group.add_argument("--smiles", help="Direct SMILES string (supports modified/glycosylated peptides)")
    group.add_argument("--input", type=Path, help="Batch input file (.csv, .xlsx, .txt, .fasta)")

    parser.add_argument("--gamma", help="Comma-separated 1-based gamma-Glu positions (e.g. 1 or 1,2,3)")
    parser.add_argument("--d-sites", help="Comma-separated 1-based D-isomer positions (e.g. 1,2)")
    parser.add_argument("--output", type=Path, help="Output file path (.xlsx, .csv, or .json)")

    # 3D Physical Filter & 30ns x 3 MD Options
    parser.add_argument(
        "--with-3d",
        action="store_true",
        help="Enable Layer-2 Stage A 3D physical filter (comp2, zero GPU; auto-hits 28-peptide 30nsx3 cache)",
    )
    parser.add_argument(
        "--stage-b-24ps",
        action="store_true",
        help="Also run local GPU 24 ps Stage B MD (comp3) for uncached anchored peptides (implies --with-3d)",
    )
    parser.add_argument(
        "--md30-source",
        type=Path,
        help="Path to already-computed 30 ns x 3 MD outputs (run_colab_long_md.py dir, CSV, or JSON; implies --with-3d)",
    )
    parser.add_argument(
        "--export-md30-bundle",
        type=Path,
        help="Export Stage A poses + OpenFF XMLs + manifest.json + run_colab_long_md.py for WSL2/Colab/Cloud GPU (implies --with-3d)",
    )
    parser.add_argument(
        "--run-md30",
        action="store_true",
        help="Opt-in: run long explicit-water MD locally on GPU for uncached peptides (slow; capped by --md30-top-k; implies --with-3d)",
    )
    parser.add_argument("--md30-ns", type=float, default=30.0, help="Production ns per replicate for --run-md30 (default: 30.0)")
    parser.add_argument("--md30-reps", type=int, default=3, help="Number of replicates for --run-md30 (default: 3)")
    parser.add_argument("--md30-top-k", type=int, default=3, help="Safety cap on how many uncached peptides --run-md30 will launch (default: 3)")
    parser.add_argument("--md30-out-dir", type=Path, default=Path("md30_local_runs"), help="Output directory for --run-md30")
    parser.add_argument(
        "--profile",
        choices=list(MD30_PROFILES.keys()),
        default="balanced",
        help="Layer-3 30ns x 3 risk profile: balanced (default), high_spec, or high_recall",
    )
    parser.add_argument(
        "--ref-peptide",
        default="auto",
        help="Matched-pair parent reference for Layer-3B SAR Delta: auto (g-EV/g-EVG), g-EVG, g-EV, none, or custom",
    )
    parser.add_argument(
        "--strict-sar-parent",
        action="store_true",
        help="Escalate CLIFF_SEVERE parent-Delta warnings in Layer-3B (tight SAR lead-optimization mode)",
    )
    parser.add_argument("--n-confs", type=int, default=64, help="Stage A ETKDGv3 conformers (default: 64)")
    parser.add_argument("--use-vina", action="store_true", help="Include local AutoDock Vina anchored scoring in Stage A if installed")
    parser.add_argument("--no-precomputed", action="store_true", help="Disable instant lookup against the 28-peptide P1.5/30ns library")
    args = parser.parse_args()

    use_3d = bool(args.with_3d or args.stage_b_24ps or args.md30_source or args.export_md30_bundle or args.run_md30)
    ext_md30_idx = _index_md30_external(args.md30_source) if args.md30_source else {}
    md30_budget = [max(0, int(args.md30_top_k))]

    predictor = get_predictor()

    if args.input:
        content = args.input.read_bytes()
        rows = parse_batch_bytes(args.input.name, content)
        out = run_batch_predictions(predictor, rows)
        print(
            f"Processed {out['total_submitted']} rows: "
            f"{out['n_success']} succeeded, {out['n_errors']} errors."
        )
        print("2D Tier summary:", json.dumps(out["tier_counts"], ensure_ascii=False))
        if out["errors"]:
            for err in out["errors"][:5]:
                print(f"  [error] row {err['row']} ({err['query_id']}): {err['error']}", file=sys.stderr)

        bundle_candidates: list[dict[str, Any]] = []
        if use_3d:
            enriched_results: list[dict[str, Any]] = []
            light_counts = {"green": 0, "amber": 0, "red": 0}
            for r in out["results"]:
                enr, raw_3d = _attach_3d_for_row(r, ext_md30_idx, args, md30_budget)
                enriched_results.append(enr)
                fl = enr["structure_3d"]["verdict"]["final_light"]
                if fl in light_counts:
                    light_counts[fl] += 1
                if args.export_md30_bundle and raw_3d and raw_3d.get("anchor_found"):
                    bundle_candidates.append({
                        "query_id": enr.get("query_id"),
                        "label": enr["structure"]["compact_label"],
                        "residues": enr["structure"].get("residues", ""),
                        "result_3d": raw_3d,
                    })
            out["results"] = enriched_results
            out["structure_3d_summary"] = {
                "profile": args.profile,
                "ref_peptide": args.ref_peptide,
                "strict_sar_parent": args.strict_sar_parent,
                "light_counts": light_counts,
            }
            print("3D 3-Tier summary:", json.dumps(out["structure_3d_summary"], ensure_ascii=False))

            if args.export_md30_bundle and bundle_candidates:
                binfo = prepare_md30_bundle(bundle_candidates, args.export_md30_bundle)
                out["md30_bundle"] = binfo
                print(
                    f"Exported 30 ns x 3 MD bundle ({binfo['n_peptides']} anchored peptides, "
                    f"OpenFF XML ready={binfo['n_openff_xml_ready']}) -> {binfo['bundle_dir']}"
                )
                print(f"  Run on WSL2 / Colab / Cloud GPU:\n    {binfo['run_command_hint']}")

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            ext = args.output.suffix.lower()
            if ext == ".csv":
                args.output.write_bytes(_export_combined_csv(out["results"]) if use_3d else export_results_csv(out["results"]))
            elif ext == ".json":
                args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                args.output.write_bytes(_export_combined_xlsx(out["results"]) if use_3d else export_results_xlsx(out["results"]))
            print(f"Saved results to {args.output}")
        else:
            for r in out["results"][:15]:
                s, ta, tb = r["structure"], r["track_a"], r["track_b"]
                st_tag = "B-γ" if tb.get("stratum") == "gamma" else "B-α"
                line = (
                    f"  {r['query_id']:14s} | {s['compact_label']:16s} | {r['tier']:30s} | "
                    f"CaSR={ta['casr_prob']:.3f} ({ta['ad_light']:5s}) | "
                    f"SensPU[{st_tag}]=Top {tb['top_percent']:4.1f}%"
                )
                if use_3d:
                    v = r["structure_3d"]["verdict"]
                    c2s = f"{v['comp2']:+.2f}" if v["comp2"] is not None else "—"
                    c3s = f"{v['comp3']:+.2f}" if v["comp3"] is not None else "—"
                    line += (
                        f" | 3D[{v['decision_layer']}]={str(v['final_light']).upper():5s}"
                        f" (c2={c2s}, c3={c3s}, QC={v['qc_pass']}, SAR={v['sar_cliff_level'] or '-'})"
                    )
                print(line)
        return

    res = predictor.predict_single(
        mode="smiles" if args.smiles else "sequence",
        sequence=args.seq or "",
        gamma_sites=args.gamma,
        d_sites=args.d_sites,
        smiles=args.smiles or "",
        include_svg=False,
    )
    if use_3d:
        res, raw_3d = _attach_3d_for_row(res, ext_md30_idx, args, md30_budget)
        if args.export_md30_bundle and raw_3d and raw_3d.get("anchor_found"):
            binfo = prepare_md30_bundle(
                [{
                    "query_id": res["structure"]["compact_label"],
                    "label": res["structure"]["compact_label"],
                    "residues": res["structure"].get("residues", ""),
                    "result_3d": raw_3d,
                }],
                args.export_md30_bundle,
            )
            res["md30_bundle"] = binfo
            print(f"Exported 30 ns x 3 MD bundle -> {binfo['bundle_dir']}", file=sys.stderr)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ext = args.output.suffix.lower()
        if ext == ".csv":
            args.output.write_bytes(_export_combined_csv([res]) if use_3d else export_results_csv([res]))
        elif ext == ".xlsx":
            args.output.write_bytes(_export_combined_xlsx([res]) if use_3d else export_results_xlsx([res]))
        else:
            args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved output to {args.output}")
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
