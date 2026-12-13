"""KokumiLei CLI batch & single prediction script.

Examples:
    python predict_cli.py --seq "γ-EVG"
    python predict_cli.py --seq "EEEY" --gamma 1,2,3
    python predict_cli.py --smiles "CC(C)[C@H](NC(=O)CC[C@H](N)C(=O)O)C(=O)NCC(=O)O"
    python predict_cli.py --input data/sample_batch.csv --output predictions.xlsx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from core.batch_io import (
    export_results_csv,
    export_results_xlsx,
    parse_batch_bytes,
    run_batch_predictions,
)
from core.predictor import get_predictor


def main():
    parser = argparse.ArgumentParser(description="KokumiLei Dual-Track Kokumi Peptide Predictor CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seq", help="Peptide sequence (e.g. EVG, γ-EVG, g-EEEY, EWVPVTK)")
    group.add_argument("--smiles", help="Direct SMILES string (supports modified/glycosylated peptides)")
    group.add_argument("--input", type=Path, help="Batch input file (.csv, .xlsx, .txt, .fasta)")

    parser.add_argument("--gamma", help="Comma-separated 1-based gamma-Glu positions (e.g. 1 or 1,2,3)")
    parser.add_argument("--d-sites", help="Comma-separated 1-based D-isomer positions (e.g. 1,2)")
    parser.add_argument("--output", type=Path, help="Output file path (.xlsx, .csv, or .json)")
    args = parser.parse_args()

    predictor = get_predictor()

    if args.input:
        content = args.input.read_bytes()
        rows = parse_batch_bytes(args.input.name, content)
        out = run_batch_predictions(predictor, rows)
        print(
            f"Processed {out['total_submitted']} rows: "
            f"{out['n_success']} succeeded, {out['n_errors']} errors."
        )
        print("Tier summary:", json.dumps(out["tier_counts"], ensure_ascii=False))
        if out["errors"]:
            for err in out["errors"][:5]:
                print(f"  [error] row {err['row']} ({err['query_id']}): {err['error']}", file=sys.stderr)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            ext = args.output.suffix.lower()
            if ext == ".csv":
                args.output.write_bytes(export_results_csv(out["results"]))
            elif ext == ".json":
                args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                args.output.write_bytes(export_results_xlsx(out["results"]))
            print(f"Saved results to {args.output}")
        else:
            for r in out["results"][:15]:
                s, ta, tb = r["structure"], r["track_a"], r["track_b"]
                st_tag = "B-γ" if tb.get("stratum") == "gamma" else "B-α"
                print(
                    f"  {r['query_id']:14s} | {s['compact_label']:16s} | {r['tier']:32s} | "
                    f"CaSR={ta['casr_prob']:.3f} ({ta['ad_light']:5s}, AD={ta['ad_tanimoto']:.2f}) | "
                    f"SensPU[{st_tag}]=Top {tb['top_percent']:4.1f}% (within={tb['within_stratum_top_percent']:4.1f}%)"
                )
        return

    res = predictor.predict_single(
        mode="smiles" if args.smiles else "sequence",
        sequence=args.seq or "",
        gamma_sites=args.gamma,
        d_sites=args.d_sites,
        smiles=args.smiles or "",
        include_svg=False,
    )
    if args.output and args.output.suffix.lower() == ".json":
        args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON to {args.output}")
    else:
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
