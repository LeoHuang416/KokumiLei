"""Dual-Track parent-peptide prediction API router (Track A hCaSR + Track B Sensory PU)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from core.batch_io import (
    export_results_csv,
    export_results_xlsx,
    parse_batch_bytes,
    run_batch_predictions,
)
from core.peptide_parser import SUPPORTED_NONSTANDARD, parse_peptide, parse_smiles_input
from core.predictor import get_predictor

router = APIRouter(prefix="/api", tags=["dual-track"])
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class ParseRequest(BaseModel):
    mode: str = Field(default="sequence", pattern="^(sequence|smiles)$")
    sequence: str = ""
    gamma_sites: list[int] | None = None
    d_sites: list[int] | None = None
    smiles: str = ""
    label: str | None = None


class PredictRequest(ParseRequest):
    include_svg: bool = True


class ExportRequest(BaseModel):
    format: str = Field(default="xlsx", pattern="^(xlsx|csv)$")
    results: list[dict[str, Any]]


@router.get("/health")
def health():
    pred = get_predictor()
    return {
        "status": "ok",
        "service": "KokumiLei",
        "track_a_n": pred.track_a["n_train"],
        "track_b_pos": pred.track_b["n_pos"],
        "track_b_unlabeled": pred.track_b.get("n_unlabeled", pred.track_b.get("n_unlabeled_alpha", 844)),
        "track_b_gamma_decoys": pred.track_b.get("n_gamma_decoys", len(pred.u_ref_gamma)),
        "track_b_model": pred.track_b.get("model_name", "PU_Deconfounded_DualStratum"),
    }


@router.get("/methods")
def methods():
    pred = get_predictor()
    return {
        **pred.methods_summary,
        "supported_nonstandard": SUPPORTED_NONSTANDARD,
    }


@router.post("/parse")
def parse_structure(req: ParseRequest):
    try:
        if req.mode == "smiles":
            parsed, _ = parse_smiles_input(req.smiles, label=req.label)
        else:
            parsed, _ = parse_peptide(
                req.sequence,
                gamma_sites=req.gamma_sites,
                d_sites=req.d_sites,
            )
        return {"ok": True, "structure": parsed.to_dict()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/predict")
def predict_single(req: PredictRequest):
    pred = get_predictor()
    try:
        res = pred.predict_single(
            mode=req.mode,
            sequence=req.sequence,
            gamma_sites=req.gamma_sites,
            d_sites=req.d_sites,
            smiles=req.smiles,
            label=req.label,
            include_svg=req.include_svg,
        )
        return {"ok": True, "prediction": res}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/batch")
async def predict_batch(file: UploadFile = File(...)):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        rows = parse_batch_bytes(file.filename or "batch.csv", content)
        pred = get_predictor()
        batch_out = run_batch_predictions(pred, rows)
        return {"ok": True, "filename": file.filename, **batch_out}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/export")
def export_batch(req: ExportRequest):
    if not req.results:
        raise HTTPException(status_code=400, detail="No prediction rows provided for export.")
    if req.format == "csv":
        data = export_results_csv(req.results)
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="KokumiLei_predictions.csv"'},
        )
    data = export_results_xlsx(req.results)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="KokumiLei_predictions.xlsx"'},
    )


@router.get("/template")
def download_template(fmt: str = Query(default="csv", pattern="^(csv|fasta)$")):
    if fmt == "fasta":
        fasta_text = (
            ">gamma_EVG_ref\nγ-EVG\n"
            ">alpha_EVG_ctrl\nEVG\n"
            ">mushroom_EWVPVTK\nEWVPVTK\n"
            ">yamamoto_gEEEY\ngE-gE-gE-Y\n"
        )
        return Response(
            content=fasta_text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="KokumiLei_template.fasta"'},
        )
    sample_path = DATA_DIR / "sample_batch.csv"
    data = sample_path.read_bytes()
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="KokumiLei_template.csv"'},
    )
