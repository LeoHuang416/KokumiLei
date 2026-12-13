"""Batch file ingestion (CSV, XLSX, TXT, FASTA) and styled Excel/CSV export for KokumiLei."""
from __future__ import annotations

import csv
import io
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

from core.peptide_parser import parse_peptide, parse_smiles_input

MAX_BATCH_ROWS = 500

SEQ_COL_CANDIDATES = ("sequence", "residues", "peptide", "seq", "peptide_sequence", "序列", "肽序列")
SMI_COL_CANDIDATES = ("smiles", "isomeric_smiles", "canonical_smiles", "structure")
GAMMA_COL_CANDIDATES = ("gamma_sites", "gamma", "gamma_pos", "γ位点")
D_COL_CANDIDATES = ("d_sites", "d_pos", "d_isomer_sites", "d位点")
ID_COL_CANDIDATES = ("id", "sample_id", "name", "peptide_id", "名称", "编号")

TIER_ORDER = {
    "Tier1_DualTrack_HighPriority": 1,
    "Tier2_SensoryPU_High_CheckCaSR": 2,
    "Tier2_CaSR_High_MechanismLead": 3,
    "Tier2_BorderlineAD_CaSR_Lead": 4,
    "Tier3_LowerPriority": 5,
    "Hold_CaSR_Inactive_or_Conflict": 6,
    "Confirmed_Sensory_Positive": 7,
    "Confirmed_Sensory_Cond_Negative": 8,
}

TIER_FILLS = {
    "Tier1_DualTrack_HighPriority": PatternFill("solid", fgColor="DCFCE7"),
    "Tier2_SensoryPU_High_CheckCaSR": PatternFill("solid", fgColor="E0F2FE"),
    "Tier2_CaSR_High_MechanismLead": PatternFill("solid", fgColor="FEF3C7"),
    "Tier2_BorderlineAD_CaSR_Lead": PatternFill("solid", fgColor="FFEDD5"),
    "Hold_CaSR_Inactive_or_Conflict": PatternFill("solid", fgColor="FEE2E2"),
    "Confirmed_Sensory_Positive": PatternFill("solid", fgColor="D1FAE5"),
    "Confirmed_Sensory_Cond_Negative": PatternFill("solid", fgColor="FCE7F3"),
}


def _find_col(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers if h}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def parse_batch_bytes(filename: str, content: bytes) -> list[dict[str, Any]]:
    """Parse uploaded CSV / XLSX / TXT / FASTA into normalized input rows."""
    lower_name = (filename or "").lower()
    raw_rows: list[dict[str, Any]] = []

    if lower_name.endswith(".xlsx") or lower_name.endswith(".xlsm"):
        wb = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            ws = wb.active
            all_vals = list(ws.iter_rows(values_only=True))
        finally:
            wb.close()
        if not all_vals:
            raise ValueError("Uploaded Excel file is empty.")
        headers = [str(h).strip() if h is not None else "" for h in all_vals[0]]
        has_header = any(
            _find_col(headers, grp) is not None
            for grp in (SEQ_COL_CANDIDATES, SMI_COL_CANDIDATES)
        )
        if has_header:
            for row in all_vals[1:]:
                if not any(v is not None and str(v).strip() for v in row):
                    continue
                raw_rows.append({
                    headers[i]: ("" if row[i] is None else str(row[i]).strip())
                    for i in range(min(len(headers), len(row)))
                    if headers[i]
                })
        else:
            for idx, row in enumerate(all_vals, start=1):
                val = "" if not row or row[0] is None else str(row[0]).strip()
                if val:
                    raw_rows.append({"id": f"Row_{idx}", "sequence": val})

    elif lower_name.endswith(".fasta") or lower_name.endswith(".fa") or lower_name.endswith(".faa"):
        text = content.decode("utf-8-sig", errors="replace")
        cur_id = None
        cur_seq: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_seq:
                    raw_rows.append({"id": cur_id or f"Seq_{len(raw_rows)+1}", "sequence": "".join(cur_seq)})
                cur_id = line[1:].strip().split()[0] if len(line) > 1 else f"Seq_{len(raw_rows)+1}"
                cur_seq = []
            else:
                cur_seq.append(line)
        if cur_seq:
            raw_rows.append({"id": cur_id or f"Seq_{len(raw_rows)+1}", "sequence": "".join(cur_seq)})

    elif lower_name.endswith(".csv") or lower_name.endswith(".tsv"):
        text = content.decode("utf-8-sig", errors="replace")
        delim = "\t" if lower_name.endswith(".tsv") else ","
        reader = csv.reader(io.StringIO(text), delimiter=delim)
        rows_list = [r for r in reader if any(c.strip() for c in r)]
        if not rows_list:
            raise ValueError("Uploaded CSV/TSV file is empty.")
        headers = [h.strip() for h in rows_list[0]]
        has_header = any(
            _find_col(headers, grp) is not None
            for grp in (SEQ_COL_CANDIDATES, SMI_COL_CANDIDATES)
        )
        if has_header:
            for row in rows_list[1:]:
                raw_rows.append({
                    headers[i]: row[i].strip() if i < len(row) else ""
                    for i in range(len(headers))
                    if headers[i]
                })
        else:
            for idx, row in enumerate(rows_list, start=1):
                raw_rows.append({"id": f"Row_{idx}", "sequence": row[0].strip()})
    else:
        # Plain text: one sequence per line (supports optional FASTA or comma/tab separated)
        text = content.decode("utf-8-sig", errors="replace")
        if any(line.lstrip().startswith(">") for line in text.splitlines()):
            return parse_batch_bytes("input.fasta", content)
        for idx, line in enumerate(text.splitlines(), start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            raw_rows.append({"id": f"Row_{idx}", "sequence": s})

    if not raw_rows:
        raise ValueError("No valid peptide sequences or SMILES rows found in uploaded file.")
    if len(raw_rows) > MAX_BATCH_ROWS:
        raise ValueError(f"Batch limit exceeded: {len(raw_rows)} rows (maximum {MAX_BATCH_ROWS} per request).")

    headers_all = list(raw_rows[0].keys())
    seq_col = _find_col(headers_all, SEQ_COL_CANDIDATES)
    smi_col = _find_col(headers_all, SMI_COL_CANDIDATES)
    gamma_col = _find_col(headers_all, GAMMA_COL_CANDIDATES)
    d_col = _find_col(headers_all, D_COL_CANDIDATES)
    id_col = _find_col(headers_all, ID_COL_CANDIDATES)

    normalized: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows, start=1):
        row_id = (r.get(id_col, "") if id_col else "").strip() or f"Q{idx:03d}"
        seq_val = (r.get(seq_col, "") if seq_col else "").strip()
        smi_val = (r.get(smi_col, "") if smi_col else "").strip()
        gamma_val = (r.get(gamma_col, "") if gamma_col else "").strip()
        d_val = (r.get(d_col, "") if d_col else "").strip()

        if smi_val and not seq_val:
            normalized.append({"query_id": row_id, "mode": "smiles", "smiles": smi_val, "label": row_id})
        elif seq_val:
            normalized.append({
                "query_id": row_id,
                "mode": "sequence",
                "sequence": seq_val,
                "gamma_sites": gamma_val if gamma_val else None,
                "d_sites": d_val if d_val else None,
            })
        elif smi_val:
            normalized.append({"query_id": row_id, "mode": "smiles", "smiles": smi_val, "label": row_id})
        else:
            normalized.append({"query_id": row_id, "mode": "error", "error": "Missing sequence and SMILES."})
    return normalized


def run_batch_predictions(predictor, normalized_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run batch predictions, capturing per-row parse errors without aborting valid rows."""
    valid_indices: list[int] = []
    parsed_items = []
    errors: list[dict[str, Any]] = []

    for idx, item in enumerate(normalized_rows):
        qid = item["query_id"]
        if item.get("mode") == "error":
            errors.append({"row": idx + 1, "query_id": qid, "input": "", "error": item["error"]})
            continue
        try:
            if item["mode"] == "smiles":
                parsed, mol = parse_smiles_input(item["smiles"], label=item.get("label") or qid)
            else:
                parsed, mol = parse_peptide(
                    item["sequence"],
                    gamma_sites=item.get("gamma_sites"),
                    d_sites=item.get("d_sites"),
                )
            valid_indices.append(idx)
            parsed_items.append((parsed, mol))
        except Exception as exc:
            errors.append({
                "row": idx + 1,
                "query_id": qid,
                "input": item.get("sequence") or item.get("smiles") or "",
                "error": str(exc),
            })

    preds = predictor.predict_parsed_batch(parsed_items, include_svg=False) if parsed_items else []
    enriched: list[dict[str, Any]] = []
    for orig_idx, pred in zip(valid_indices, preds):
        pred["query_id"] = normalized_rows[orig_idx]["query_id"]
        pred["row_index"] = orig_idx + 1
        enriched.append(pred)

    # Sort by priority tier then sensory PU percentile desc, then CaSR prob desc
    enriched.sort(
        key=lambda d: (
            TIER_ORDER.get(d["tier"], 99),
            -d["track_b"]["sensory_pct"],
            -d["track_a"]["casr_prob"],
        )
    )

    tier_counts: dict[str, int] = {}
    stratum_counts: dict[str, int] = {"gamma": 0, "alpha": 0}
    for item in enriched:
        tier_counts[item["tier"]] = tier_counts.get(item["tier"], 0) + 1
        st = item["track_b"].get("stratum", "alpha")
        stratum_counts[st] = stratum_counts.get(st, 0) + 1

    return {
        "total_submitted": len(normalized_rows),
        "n_success": len(enriched),
        "n_errors": len(errors),
        "tier_counts": tier_counts,
        "stratum_counts": stratum_counts,
        "results": enriched,
        "errors": errors,
    }


def flatten_result_row(r: dict[str, Any]) -> dict[str, Any]:
    s = r["structure"]
    ta = r["track_a"]
    tb = r["track_b"]
    ev = r["evidence"]
    return {
        "query_id": r.get("query_id", ""),
        "label": s["compact_label"],
        "residues": s["residues"] or "",
        "residue_len": s["residue_len"] if s["residue_len"] is not None else "",
        "gamma_sites": "|".join(str(x) for x in s["gamma_sites"]),
        "d_sites": "|".join(str(x) for x in s["d_sites"]),
        "priority_tier": r["tier"],
        "track_a_casr_prob": ta["casr_prob"],
        "track_a_pred_pec50": ta.get("pred_pec50") if ta.get("pred_pec50") is not None else "",
        "track_a_pred_ec50_uM": ta.get("pred_ec50_uM") if ta.get("pred_ec50_uM") is not None else "",
        "track_a_ad_tanimoto": ta["ad_tanimoto"],
        "track_a_ad_light": ta["ad_light"],
        "track_a_ad_status": ta["ad_code"],
        "track_b_stratum": tb.get("stratum", ""),
        "track_b_branch": tb.get("branch", ""),
        "track_b_sensory_pct": tb["sensory_pct"],
        "track_b_top_percent": tb["top_percent"],
        "track_b_within_stratum_pct": tb.get("within_stratum_pct", tb["sensory_pct"]),
        "track_b_within_stratum_top_percent": tb.get("within_stratum_top_percent", tb["top_percent"]),
        "track_b_pu_score": tb["sensory_pu_score"],
        "track_b_stratum_ad_tanimoto": tb["ad_tanimoto"],
        "known_evidence_status": ev["code"],
        "known_sample_id": ev["sample_id"] or "",
        "known_dois": "; ".join(ev["dois"]),
        "mol_wt": s["mol_wt"],
        "formula": s["formula"],
        "isomeric_smiles": s["isomeric_smiles"],
        "inchikey": s["inchikey"],
    }


def export_results_csv(results: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    rows = [flatten_result_row(r) for r in results]
    if not rows:
        return b""
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def export_results_xlsx(results: list[dict[str, Any]]) -> bytes:
    rows = [flatten_result_row(r) for r in results]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "KokumiLei_Predictions"

    hdr_fill = PatternFill("solid", fgColor="16324F")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)

    if rows:
        headers = list(rows[0].keys())
        ws.append(headers)
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.fill = hdr_fill
            c.font = hdr_font
            c.alignment = Alignment(horizontal="center", vertical="center")

        for r_idx, row in enumerate(rows, start=2):
            ws.append([row[h] for h in headers])
            fill = TIER_FILLS.get(row["priority_tier"])
            if fill is not None:
                ws.cell(row=r_idx, column=7).fill = fill

        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for col in ws.columns:
            max_len = max((len(str(c.value or "")) for c in col), default=8)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 3, 12), 42)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
