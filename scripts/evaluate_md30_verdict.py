"""Standalone 30 ns x 3 Explicit-Water MD Batch Verdict & Matched-Pair SAR Evaluator.

Reads 30 ns x 3 MD outputs from:
  1. A `run_colab_long_md.py` output directory (`<tag>/rep*/summary.json`)
  2. A master or summary CSV/TSV (e.g., `data/structure_3d/all28_30ns_x3_master_table.csv` or `long_md_summary_table.csv`)
  3. A JSON file (single record, list, or `long_md_aggregate_summary.json`)

Applies the calibrated KokumiLei 3-tier decision engine (`core/structure3d.py`):
  - Layer 2: Frozen gamma-27 standardized continuous `comp2` (Stage A) / `comp3` (Stage A + 24ps)
  - Layer 3: 30 ns x 3 equilibrium physical gates (`dual_anchor_occ`, `nt_rmsd`, `dG+strain`, `lobe_open`, `strain_guard`)
             + Convergence QC (`half_drift_dG > 5.0 kcal/mol` or `half_drift_pkt > 0.25 A` blocks direct GREEN)
             + Continuous `comp30_full` / `comp30_pure`
  - Layer 3B: Dual-baseline Matched-Pair Delta (vs parent reference `g-EVG`/`g-EV`/custom + vs gamma-12 active median)

Examples:
    python scripts/evaluate_md30_verdict.py
    python scripts/evaluate_md30_verdict.py --profile high_spec --output md30_verdicts.xlsx
    python scripts/evaluate_md30_verdict.py --input path/to/outputs_rtx4070 --ref-peptide g-EVG --output report.xlsx
    python scripts/evaluate_md30_verdict.py --input my_md30.csv --strict-sar-parent --output report.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.structure3d import (  # noqa: E402
    DATA_3D_DIR,
    MD30_PROFILES,
    evaluate_four_lights,
    evaluate_matched_pair_delta,
    get_3d_library,
    get_threshold_config,
    load_md30_records,
)


def _infer_residue_len(rec: dict[str, Any]) -> int | None:
    res = str(rec.get("residues") or "").strip()
    if not res:
        return None
    cleaned = re.sub(r"\[[^\]]+\]", "X", res)
    cleaned = re.sub(r"[^A-Za-z]", "", cleaned)
    return len(cleaned) if cleaned else None


def _infer_anchor_type(rec: dict[str, Any]) -> str:
    sid = str(rec.get("sample_id") or "").strip()
    if sid.startswith(("a-", "α-")):
        return "alpha_peptide"
    return "gamma_zwitterion"


def evaluate_md30_batch(
    source_path: str | Path,
    profile: str = "balanced",
    ref_peptide: str = "auto",
    strict_sar_parent: bool = False,
    join_library: bool = True,
) -> dict[str, Any]:
    """Evaluate all records from a 30 ns x 3 MD source using the unified KokumiLei 3-tier engine."""
    raw_records = load_md30_records(source_path)
    if not raw_records:
        raise ValueError(f"No valid 30 ns MD records parsed from: {source_path}")

    lib = get_3d_library()
    # Index input records too so custom user references inside the same batch can act as parent ref
    in_by_sid = {str(r.get("sample_id", "")).strip(): r for r in raw_records if r.get("sample_id")}
    in_by_tag = {str(r.get("cliff_tag", "")).strip(): r for r in raw_records if r.get("cliff_tag")}

    def _resolve_ref(res_len: int | None) -> tuple[str | None, dict[str, Any] | None]:
        spec = (ref_peptide or "auto").strip()
        if spec.lower() in ("none", "off", ""):
            return None, None
        if spec.lower() != "auto":
            cand_in = in_by_sid.get(spec) or in_by_tag.get(spec)
            if cand_in is not None:
                return str(cand_in.get("sample_id") or spec), cand_in
        return lib.get_reference_md30(spec, residue_len=res_len)

    evaluated_rows: list[dict[str, Any]] = []
    for rec in raw_records:
        tag = str(rec.get("cliff_tag") or "")
        sid = str(rec.get("sample_id") or tag)

        # Optional enrichment with built-in P1.5 24ps metrics & Track A OOF probability
        p15_match = None
        if join_library:
            p15_match = lib.p15_by_tag.get(tag) or lib.p15_by_sid.get(sid)

        anc_cb = rec.get("anc_cb_cos") if rec.get("anc_cb_cos") is not None else (p15_match["anc_cb_cos"] if p15_match else None)
        anc_st = rec.get("anc_strain_kcal") if rec.get("anc_strain_kcal") is not None else (p15_match["anc_strain_kcal"] if p15_match else None)
        pkt_24 = rec.get("md_pocket_rmsd_24ps_A") if rec.get("md_pocket_rmsd_24ps_A") is not None else (p15_match["md_pocket_rmsd_A"] if p15_match else None)
        nt_24 = rec.get("md_nt_rmsd_final_24ps_A") if rec.get("md_nt_rmsd_final_24ps_A") is not None else (p15_match["md_nt_rmsd_final"] if p15_match else None)
        p2d = rec.get("oof_prob_2d") if rec.get("oof_prob_2d") is not None else (p15_match.get("oof_prob_2d") if p15_match else lib.oof_by_sid.get(sid))
        casr_y = rec.get("casr_y") if rec.get("casr_y") is not None else (p15_match["casr_y"] if p15_match else None)
        residues = rec.get("residues") or (p15_match["residues"] if p15_match else "")
        res_len = _infer_residue_len({"residues": residues}) or (p15_match["residue_len"] if p15_match else None)
        anchor_type = p15_match["anchor_type"] if p15_match else _infer_anchor_type(rec)

        ref_name, ref_md30 = _resolve_ref(res_len)
        pair_delta = evaluate_matched_pair_delta(
            rec,
            ref_md30_raw=ref_md30,
            ref_name=ref_name,
            cand_name=sid,
        )

        verdict = evaluate_four_lights(
            anc_cb,
            anc_st,
            pkt_24,
            nt_24,
            anchor_type=anchor_type,
            md30=rec,
            pair_delta=pair_delta,
            track_a_prob=p2d,
            profile=profile,
            strict_sar_parent=strict_sar_parent,
        )
        l3 = verdict["three_tier"]["layer3_md30"]
        dp = (pair_delta or {}).get("delta_parent") or {}
        dc = (pair_delta or {}).get("delta_cohort") or {}

        evaluated_rows.append({
            "cliff_tag": tag,
            "sample_id": sid,
            "residues": residues,
            "cliff_family": rec.get("cliff_family") or (p15_match["cliff_family"] if p15_match else ""),
            "cohort_role": rec.get("cohort_role") or (p15_match["cohort_role"] if p15_match else ""),
            "casr_y": casr_y,
            "anchor_type": anchor_type,
            "n_reps": l3["qc"]["n_reps"],
            "p_2d": p2d,
            "anc_cb_cos": anc_cb,
            "anc_strain_kcal": anc_st,
            "comp2": verdict["comp2"],
            "comp2_light": verdict["comp2_light"],
            "comp3": verdict["comp3"],
            "comp3_light": verdict["comp3_light"],
            "md30_dual_anchor_occ": l3["metrics"]["md30_dual_anchor_occ_mean"],
            "md30_nt_rmsd_A": l3["metrics"]["md30_nt_rmsd_mean_A"],
            "md30_pocket_rmsd_A": l3["metrics"]["md30_pocket_rmsd_mean_A"],
            "md30_lobe_open_dA": l3["metrics"]["md30_lobe_open_mean_dA"],
            "md30_dG_MMGBSA_kcal": l3["metrics"]["md30_dG_MMGBSA_mean_kcal"],
            "md30_dG_plus_strain_kcal": l3["metrics"]["md30_dG_plus_strain_mean_kcal"],
            "md30_half_drift_dG_kcal": l3["qc"]["half_drift_dG_kcal"],
            "md30_half_drift_pkt_A": l3["qc"]["half_drift_pkt_A"],
            "md30_rep_sd_dG_kcal": l3["qc"]["rep_sd_dG_kcal"],
            "comp30_full": verdict["comp30_full"],
            "comp30_pure": verdict["comp30_pure"],
            "l3_light": l3["l3_light"],
            "qc_pass": l3["qc"]["qc_pass"],
            "qc_downgraded_green": l3["qc"]["qc_downgraded_green"],
            "qc_flags": "; ".join(l3["qc"]["qc_flags"]),
            "qc_info_flags": "; ".join(l3["qc"]["qc_info_flags"]),
            "red_reasons": "; ".join(l3["red_reasons"]),
            "amber_reasons": "; ".join(l3["amber_reasons"]),
            "ref_parent": ref_name,
            "d_parent_dG_plus_strain": dp.get("d_dG_plus_strain_kcal"),
            "d_parent_pocket_rmsd_A": dp.get("d_pocket_rmsd_A"),
            "d_parent_nt_rmsd_A": dp.get("d_nt_rmsd_A"),
            "d_parent_dual_occ": dp.get("d_dual_anchor_occ"),
            "d_cohort_dG_plus_strain": dc.get("d_dG_plus_strain_kcal"),
            "sar_cliff_level": verdict["sar_cliff_level"],
            "sar_reasons": "; ".join((pair_delta or {}).get("sar_reasons") or []),
            "final_light": verdict["final_light"],
            "verdict_code": verdict["verdict_code"],
            "action": verdict["action"],
            "rescued_by_md30": verdict["rescued_by_md30"],
            "caught_by_md30": verdict["caught_by_md30"],
            "sar_escalated": verdict["three_tier"]["sar_escalated"],
            "recommendation_zh": verdict["recommendation_zh"],
        })

    # Summary statistics
    counts = {
        "green": sum(1 for r in evaluated_rows if r["final_light"] == "green"),
        "amber": sum(1 for r in evaluated_rows if r["final_light"] == "amber"),
        "red": sum(1 for r in evaluated_rows if r["final_light"] == "red"),
    }
    qc_warns = sum(1 for r in evaluated_rows if not r["qc_pass"])

    def _confusion(sub: list[dict[str, Any]]) -> dict[str, Any] | None:
        labeled = [r for r in sub if r["casr_y"] in (0, 1)]
        if not labeled:
            return None
        n1 = sum(1 for r in labeled if r["casr_y"] == 1)
        n0 = sum(1 for r in labeled if r["casr_y"] == 0)
        if n1 == 0 or n0 == 0:
            return None
        ga = sum(1 for r in labeled if r["final_light"] == "green" and r["casr_y"] == 1)
        gi = sum(1 for r in labeled if r["final_light"] == "green" and r["casr_y"] == 0)
        aa = sum(1 for r in labeled if r["final_light"] == "amber" and r["casr_y"] == 1)
        ai = sum(1 for r in labeled if r["final_light"] == "amber" and r["casr_y"] == 0)
        ra = sum(1 for r in labeled if r["final_light"] == "red" and r["casr_y"] == 1)
        ri = sum(1 for r in labeled if r["final_light"] == "red" and r["casr_y"] == 0)
        nr_sens = (n1 - ra) / n1
        r_catch = ri / n0
        return {
            "n_total": len(labeled),
            "n_active": n1,
            "n_inactive": n0,
            "green": {"active": ga, "inactive": gi, "precision": round(ga / max(ga + gi, 1), 4)},
            "amber": {"active": aa, "inactive": ai},
            "red": {"active": ra, "inactive": ri, "npv": round(ri / max(ra + ri, 1), 4)},
            "non_red_sensitivity": round(nr_sens, 4),
            "red_inactive_catch": round(r_catch, 4),
            "balanced_acc_non_red_vs_red": round(0.5 * (nr_sens + r_catch), 4),
        }

    return {
        "source": str(source_path),
        "profile": profile,
        "ref_peptide": ref_peptide,
        "strict_sar_parent": strict_sar_parent,
        "n_total": len(evaluated_rows),
        "light_counts": counts,
        "qc_warning_count": qc_warns,
        "confusion_all": _confusion(evaluated_rows),
        "confusion_gamma_only": _confusion([r for r in evaluated_rows if r["anchor_type"] != "alpha_peptide" or r["sample_id"] != "a-LD"]),
        "threshold_config": get_threshold_config(profile),
        "records": evaluated_rows,
    }


_CSV_COLS = [
    "cliff_tag", "sample_id", "residues", "casr_y", "n_reps", "p_2d",
    "anc_cb_cos", "anc_strain_kcal", "comp2", "comp3",
    "md30_dual_anchor_occ", "md30_nt_rmsd_A", "md30_pocket_rmsd_A", "md30_lobe_open_dA",
    "md30_dG_MMGBSA_kcal", "md30_dG_plus_strain_kcal",
    "md30_half_drift_dG_kcal", "md30_half_drift_pkt_A", "md30_rep_sd_dG_kcal",
    "comp30_full", "comp30_pure", "l3_light", "qc_pass", "qc_flags",
    "ref_parent", "d_parent_dG_plus_strain", "d_parent_pocket_rmsd_A", "d_parent_nt_rmsd_A",
    "d_cohort_dG_plus_strain", "sar_cliff_level",
    "final_light", "verdict_code", "action", "rescued_by_md30", "caught_by_md30",
    "red_reasons", "amber_reasons", "sar_reasons", "recommendation_zh",
]


def export_md30_csv(report: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(_CSV_COLS)
    for r in report["records"]:
        w.writerow(["" if r.get(c) is None else r.get(c) for c in _CSV_COLS])
    return buf.getvalue().encode("utf-8-sig")


def export_md30_xlsx(report: dict[str, Any]) -> bytes:
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "MD30_3Tier_Verdicts"

    hdr_fill = PatternFill("solid", fgColor="16324F")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    fills = {
        "green": PatternFill("solid", fgColor="DCFCE7"),
        "amber": PatternFill("solid", fgColor="FEF3C7"),
        "red": PatternFill("solid", fgColor="FEE2E2"),
        "CLIFF_SEVERE": PatternFill("solid", fgColor="FEE2E2"),
        "CLIFF_MODERATE": PatternFill("solid", fgColor="FEF3C7"),
        "QC_WARN": PatternFill("solid", fgColor="FFEDD5"),
    }

    ws.append(_CSV_COLS)
    for ci in range(1, len(_CSV_COLS) + 1):
        c = ws.cell(row=1, column=ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    col_idx = {name: i + 1 for i, name in enumerate(_CSV_COLS)}
    for ri, r in enumerate(report["records"], start=2):
        ws.append([r.get(c) for c in _CSV_COLS])
        for light_col in ("l3_light", "final_light"):
            lf = fills.get(str(r.get(light_col) or ""))
            if lf:
                ws.cell(row=ri, column=col_idx[light_col]).fill = lf
        if r.get("qc_pass") is False:
            ws.cell(row=ri, column=col_idx["qc_pass"]).fill = fills["QC_WARN"]
        sf = fills.get(str(r.get("sar_cliff_level") or ""))
        if sf:
            ws.cell(row=ri, column=col_idx["sar_cliff_level"]).fill = sf

    ws.freeze_panes = "C2"
    for ci, cname in enumerate(_CSV_COLS, start=1):
        w = 32 if cname in ("red_reasons", "amber_reasons", "sar_reasons", "recommendation_zh") else (18 if len(cname) > 15 else 13)
        ws.column_dimensions[openpyxl.utils.get_column_letter(ci)].width = w

    # Sheet 2: Matched-Pair Delta view
    ws2 = wb.create_sheet("MatchedPair_SAR_Delta")
    p_cols = [
        "sample_id", "residues", "casr_y", "ref_parent",
        "d_parent_dG_plus_strain", "d_parent_pocket_rmsd_A", "d_parent_nt_rmsd_A", "d_parent_dual_occ",
        "d_cohort_dG_plus_strain", "sar_cliff_level", "sar_reasons", "final_light", "action",
    ]
    ws2.append(p_cols)
    for ci in range(1, len(p_cols) + 1):
        c = ws2.cell(row=1, column=ci)
        c.fill = hdr_fill
        c.font = hdr_font
        c.alignment = Alignment(horizontal="center", vertical="center")
    for ri, r in enumerate(report["records"], start=2):
        ws2.append([r.get(c) for c in p_cols])
        sf = fills.get(str(r.get("sar_cliff_level") or ""))
        if sf:
            ws2.cell(row=ri, column=10).fill = sf
        lf = fills.get(str(r.get("final_light") or ""))
        if lf:
            ws2.cell(row=ri, column=12).fill = lf
    ws2.freeze_panes = "B2"

    # Sheet 3: Audit & Thresholds Config
    ws3 = wb.create_sheet("Thresholds_Audit")
    ws3.append(["Key", "Value"])
    ws3.cell(row=1, column=1).fill = hdr_fill
    ws3.cell(row=1, column=1).font = hdr_font
    ws3.cell(row=1, column=2).fill = hdr_fill
    ws3.cell(row=1, column=2).font = hdr_font
    summary_kv = [
        ("source", report["source"]),
        ("profile", report["profile"]),
        ("ref_peptide", report["ref_peptide"]),
        ("strict_sar_parent", report["strict_sar_parent"]),
        ("n_total", report["n_total"]),
        ("light_counts", json.dumps(report["light_counts"], ensure_ascii=False)),
        ("qc_warning_count", report["qc_warning_count"]),
        ("confusion_gamma_only", json.dumps(report["confusion_gamma_only"], ensure_ascii=False)),
        ("threshold_config", json.dumps(report["threshold_config"], ensure_ascii=False)),
    ]
    for k, v in summary_kv:
        ws3.append([k, v])
    ws3.column_dimensions["A"].width = 24
    ws3.column_dimensions["B"].width = 100

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KokumiLei Standalone 30 ns x 3 MD Batch Verdict & Matched-Pair SAR Evaluator"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_3D_DIR / "all28_30ns_x3_master_table.csv",
        help="Path to run_colab_long_md.py output directory, master/summary CSV, or JSON (default: built-in 28-peptide master table)",
    )
    parser.add_argument(
        "--profile",
        choices=list(MD30_PROFILES.keys()),
        default="balanced",
        help="30 ns x 3 risk profile: balanced (recommended), high_spec, or high_recall",
    )
    parser.add_argument(
        "--ref-peptide",
        default="auto",
        help="Matched-pair parent reference: auto (g-EV for len<=2, g-EVG for len>=3), g-EVG, g-EV, none, or custom sample_id",
    )
    parser.add_argument(
        "--strict-sar-parent",
        action="store_true",
        help="Escalate CLIFF_SEVERE matched-pair Delta warnings into verdict downgrade (for tight SAR lead optimization)",
    )
    parser.add_argument(
        "--no-library-join",
        action="store_true",
        help="Do not auto-join built-in P1.5 24ps metrics or Track A OOF probabilities",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output report path (.xlsx, .csv, or .json)",
    )
    args = parser.parse_args()

    report = evaluate_md30_batch(
        source_path=args.input,
        profile=args.profile,
        ref_peptide=args.ref_peptide,
        strict_sar_parent=args.strict_sar_parent,
        join_library=not args.no_library_join,
    )

    print(
        f"[KokumiLei MD30 Evaluator] source={report['source']} | n={report['n_total']} | "
        f"profile={report['profile']} | ref={report['ref_peptide']} | strict_sar={report['strict_sar_parent']}"
    )
    print(
        f"  Traffic lights: GREEN={report['light_counts']['green']} | "
        f"AMBER={report['light_counts']['amber']} | RED={report['light_counts']['red']} | "
        f"QC drift warnings={report['qc_warning_count']}"
    )
    if report["confusion_gamma_only"]:
        cg = report["confusion_gamma_only"]
        print(
            f"  Ground-truth audit (gamma n={cg['n_total']}): "
            f"GREEN={cg['green']['active']}A/{cg['green']['inactive']}I (Prec={cg['green']['precision']:.1%}) | "
            f"AMBER={cg['amber']['active']}A/{cg['amber']['inactive']}I | "
            f"RED={cg['red']['active']}A/{cg['red']['inactive']}I (NPV={cg['red']['npv']:.1%}) | "
            f"NonRed-Sens={cg['non_red_sensitivity']:.1%}, Red-Catch={cg['red_inactive_catch']:.1%}, "
            f"BAcc={cg['balanced_acc_non_red_vs_red']:.3f}"
        )

    print("-" * 124)
    print(
        f"{'Sample ID':20s} | {'y':1s} | {'comp2':6s} | {'comp3':6s} | {'occ':5s} | {'ntA':5s} | {'dG+str':7s} | "
        f"{'lobe':6s} | {'QC':4s} | {'L3':5s} | {'FINAL':5s} | {'SAR Delta':14s} | Notes"
    )
    print("-" * 124)
    for r in report["records"]:
        fnum = lambda v, fmt: fmt.format(v) if v is not None else "—"
        notes = []
        if r["rescued_by_md30"]:
            notes.append("RESCUED_BY_30ns")
        if r["caught_by_md30"]:
            notes.append("CAUGHT_BY_30ns")
        if r["qc_downgraded_green"]:
            notes.append("QC_DOWNGRADED")
        if r["red_reasons"]:
            notes.append(r["red_reasons"])
        elif r["amber_reasons"]:
            notes.append(r["amber_reasons"])
        print(
            f"{str(r['sample_id'])[:20]:20s} | {str(r['casr_y'] if r['casr_y'] is not None else '-'):1s} | "
            f"{fnum(r['comp2'], '{:+6.2f}'):6s} | {fnum(r['comp3'], '{:+6.2f}'):6s} | "
            f"{fnum(r['md30_dual_anchor_occ'], '{:5.2f}'):5s} | {fnum(r['md30_nt_rmsd_A'], '{:5.2f}'):5s} | "
            f"{fnum(r['md30_dG_plus_strain_kcal'], '{:+7.1f}'):7s} | {fnum(r['md30_lobe_open_dA'], '{:+6.2f}'):6s} | "
            f"{('PASS' if r['qc_pass'] else 'WARN'):4s} | {str(r['l3_light']).upper():5s} | "
            f"{str(r['final_light']).upper():5s} | {str(r['sar_cliff_level'] or '-'):14s} | "
            f"{' ; '.join(notes)[:50]}"
        )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        ext = args.output.suffix.lower()
        if ext == ".json":
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        elif ext == ".csv":
            args.output.write_bytes(export_md30_csv(report))
        else:
            args.output.write_bytes(export_md30_xlsx(report))
        print(f"\nSaved MD30 3-tier evaluation report to {args.output}")


if __name__ == "__main__":
    main()
