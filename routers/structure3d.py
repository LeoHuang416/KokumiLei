"""FastAPI Router for P1 / P1.5 3D Docking, Physical Filter, Async Jobs & Structure Downloads."""
from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from core.peptide_parser import parse_peptide, parse_smiles_input
from core.structure3d import (
    detect_capabilities,
    get_3d_library,
    run_stage_a_filter,
    run_stage_b_gpu_md,
)

router = APIRouter(prefix="/api/3d", tags=["structure-3d"])

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_JOBS = 24


class Job3DRequest(BaseModel):
    mode: str = Field(default="sequence", pattern="^(sequence|smiles)$")
    sequence: str = ""
    gamma_sites: list[int] | None = None
    d_sites: list[int] | None = None
    smiles: str = ""
    label: str | None = None
    stage: str = Field(default="stage_a", pattern="^(stage_a|stage_b_md)$")
    use_vina: bool = True
    prefer_precomputed: bool = True


def _safe_filename(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw or "peptide").strip("_")
    return cleaned[:48] or "peptide"


def _prune_old_jobs() -> None:
    if len(_JOBS) <= _MAX_JOBS:
        return
    ordered = sorted(_JOBS.items(), key=lambda kv: kv[1]["created_at"])
    for jid, _ in ordered[:-_MAX_JOBS]:
        _JOBS.pop(jid, None)


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _JOBS_LOCK:
        if job_id in _JOBS:
            _JOBS[job_id].update(kwargs)


def _run_job_worker(job_id: str, smiles: str, label: str, stage: str, use_vina: bool) -> None:
    try:
        _update_job(job_id, status="running", pct=5, message="Starting Stage A N-terminal anchored physical filter...")
        if stage == "stage_b_md":
            # Map Stage A to 5..20% and Stage B GPU MD to 20..100%
            def cb_a(p: int, m: str):
                _update_job(job_id, pct=5 + int(p * 0.15), message=f"[Stage A] {m}")

            res_a = run_stage_a_filter(smiles, label=label, n_confs=84, use_vina=use_vina, progress_cb=cb_a)
            if not res_a.get("anchor_found"):
                _update_job(job_id, status="done", pct=100, message="Free N-terminal headgroup blocked; Stage B MD skipped.", result=res_a)
                return

            def cb_b(p: int, m: str):
                _update_job(job_id, pct=20 + int(p * 0.80), message=f"[Stage B GPU MD] {m}")

            res_b = run_stage_b_gpu_md(res_a, progress_cb=cb_b)
            _update_job(job_id, status="done", pct=100, message="Stage A + Stage B GPU explicit-water MD complete.", result=res_b)
        else:
            def cb_a(p: int, m: str):
                _update_job(job_id, pct=p, message=m)

            res_a = run_stage_a_filter(smiles, label=label, n_confs=84, use_vina=use_vina, progress_cb=cb_a)
            _update_job(job_id, status="done", pct=100, message="Stage A physical filter complete.", result=res_a)
    except Exception as exc:
        _update_job(job_id, status="error", pct=100, message=f"Failed: {exc}", error=str(exc))


@router.get("/capabilities")
def get_capabilities():
    caps = detect_capabilities()
    lib = get_3d_library()
    return {
        "ok": True,
        "capabilities": {
            "stage_a_rdkit": caps["stage_a_rdkit"],
            "vina_local": caps["vina_local"],
            "stage_b_gpu_md": caps["stage_b_gpu_md"],
            "gpu_name": caps["gpu_name"],
            "md_status_note": caps["md_status_note"],
            "assets_ready": caps["assets_ready"],
        },
        "library_counts": {
            "p1_docking_n": len(lib.p1_rows),
            "p15_cliff_n": len(lib.p15_rows),
            "p15_water_cache_n": len(lib.available_water_tags()),
        },
    }


@router.get("/assets/vft-receptor")
def get_full_vft_receptor():
    """Serve full 5K5S Chain A VFT receptor PDB (residues 20-530) for full-dodecahedron solvent box view."""
    lib = get_3d_library()
    return Response(
        content=lib.full_vft_pdb_5k5s.encode("utf-8"),
        media_type="chemical/x-pdb; charset=utf-8",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/library")
def get_library():
    lib = get_3d_library()
    return {
        "ok": True,
        "p15_cliff": lib.p15_rows,
        "p1_docking": lib.p1_rows,
        "p15_report": lib.report,
    }


@router.get("/library/cliff/{cliff_tag}")
def get_precomputed_cliff(cliff_tag: str):
    lib = get_3d_library()
    rec = lib.p15_by_tag.get(cliff_tag)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Precomputed cliff entry '{cliff_tag}' not found.")
    return {"ok": True, "result": lib.build_precomputed_result(rec)}


@router.get("/library/cliff/{cliff_tag}/download")
def download_precomputed_cliff(cliff_tag: str, fmt: str = Query(default="pdb", pattern="^(pdb|sdf)$")):
    lib = get_3d_library()
    rec = lib.p15_by_tag.get(cliff_tag)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Precomputed cliff entry '{cliff_tag}' not found.")
    res = lib.build_precomputed_result(rec)
    fname = _safe_filename(f"KokumiLei_5K5S_{rec['sample_id']}")
    if fmt == "sdf":
        if not res.get("ligand_sdf"):
            raise HTTPException(status_code=404, detail="Ligand SDF unavailable.")
        return Response(
            content=res["ligand_sdf"].encode("utf-8"),
            media_type="chemical/x-mdl-sdfile; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}.sdf"'},
        )
    if not res.get("complex_pdb"):
        raise HTTPException(status_code=404, detail="Complex PDB unavailable.")
    return Response(
        content=res["complex_pdb"].encode("utf-8"),
        media_type="chemical/x-pdb; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}_complex.pdb"'},
    )


@router.post("/jobs")
def create_3d_job(req: Job3DRequest):
    caps = detect_capabilities()
    if req.stage == "stage_b_md" and not caps["stage_b_gpu_md"] and not req.prefer_precomputed:
        raise HTTPException(status_code=400, detail=caps["md_status_note"])

    try:
        if req.mode == "smiles":
            parsed, _ = parse_smiles_input(req.smiles, label=req.label)
        else:
            parsed, _ = parse_peptide(req.sequence, gamma_sites=req.gamma_sites, d_sites=req.d_sites)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    label = req.label or parsed.compact_label
    smiles = parsed.isomeric_smiles
    job_id = uuid.uuid4().hex[:12]

    # Check instant precomputed P1.5 benchmark match when allowed
    if req.prefer_precomputed:
        pre = get_3d_library().lookup_by_smiles(smiles)
        if pre is not None:
            with _JOBS_LOCK:
                _JOBS[job_id] = {
                    "job_id": job_id,
                    "status": "done",
                    "pct": 100,
                    "stage": req.stage,
                    "label": pre["label"],
                    "message": "Loaded instant verified P1.5 precomputed result (Stage A + GPU Stage B MD).",
                    "created_at": time.time(),
                    "error": None,
                    "result": pre,
                }
                _prune_old_jobs()
            return {"ok": True, "job_id": job_id, "status": "done", "instant_cache": True}

    if req.stage == "stage_b_md" and not caps["stage_b_gpu_md"]:
        raise HTTPException(status_code=400, detail=caps["md_status_note"])

    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "pct": 2,
            "stage": req.stage,
            "label": label,
            "message": "Queued for 3D physical filter computation...",
            "created_at": time.time(),
            "error": None,
            "result": None,
        }
        _prune_old_jobs()

    worker = threading.Thread(
        target=_run_job_worker,
        args=(job_id, smiles, label, req.stage, req.use_vina),
        daemon=True,
    )
    worker.start()
    return {"ok": True, "job_id": job_id, "status": "queued", "instant_cache": False}


@router.get("/jobs/{job_id}")
def get_3d_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found or expired.")
        return {
            "ok": True,
            "job_id": job["job_id"],
            "status": job["status"],
            "pct": job["pct"],
            "stage": job["stage"],
            "label": job["label"],
            "message": job["message"],
            "error": job["error"],
            "result": job["result"],
        }


@router.get("/jobs/{job_id}/download")
def download_3d_job(job_id: str, fmt: str = Query(default="pdb", pattern="^(pdb|sdf)$")):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None or job["status"] != "done" or not job["result"]:
        raise HTTPException(status_code=404, detail="Completed 3D job result not found.")
    res = job["result"]
    fname = _safe_filename(f"KokumiLei_5K5S_{res.get('label', job_id)}")
    if fmt == "sdf":
        if not res.get("ligand_sdf"):
            raise HTTPException(status_code=404, detail="Ligand SDF unavailable for this molecule.")
        return Response(
            content=res["ligand_sdf"].encode("utf-8"),
            media_type="chemical/x-mdl-sdfile; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}.sdf"'},
        )
    if not res.get("complex_pdb"):
        raise HTTPException(status_code=404, detail="Complex PDB unavailable for this molecule.")
    return Response(
        content=res["complex_pdb"].encode("utf-8"),
        media_type="chemical/x-pdb; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}_complex.pdb"'},
    )
