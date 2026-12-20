"""FastAPI Router for P1 / P1.5 3D Docking, Physical Filter, Async Jobs & Structure Downloads."""
from __future__ import annotations

import re
import threading
import time
import uuid
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from core.peptide_parser import parse_peptide, parse_smiles_input
from core.structure3d import (
    MAX_3D_BATCH,
    MD30_PROFILES,
    detect_capabilities,
    evaluate_four_lights,
    evaluate_matched_pair_delta,
    export_3d_batch_csv,
    export_3d_batch_xlsx,
    get_3d_library,
    get_threshold_config,
    lookup_cached_3d,
    parse_3d_batch_inputs,
    run_stage_a_filter,
    run_stage_b_gpu_md,
    store_live_3d_cache,
    summarize_3d_batch_item,
)

router = APIRouter(prefix="/api/3d", tags=["structure-3d"])

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}
_MAX_JOBS = 24

_BATCH_LOCK = threading.Lock()
_BATCH_JOBS: dict[str, dict[str, Any]] = {}
_MAX_BATCH_JOBS = 12


class Batch3DItemInput(BaseModel):
    query_id: str | None = None
    label: str | None = None
    sequence: str = ""
    smiles: str = ""
    gamma_sites: list[int] | None = None
    d_sites: list[int] | None = None


class Batch3DRequest(BaseModel):
    text: str = ""
    items: list[Batch3DItemInput] | None = None
    n_confs: int = Field(default=48, ge=24, le=120)
    use_vina: bool = False
    prefer_precomputed: bool = True


class BatchStageBRequest(BaseModel):
    item_indices: list[int] = Field(default_factory=list)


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


class EvaluateMD30Request(BaseModel):
    sample_id: str | None = None
    residue_len: int | None = None
    anchor_type: str = Field(default="gamma_zwitterion", pattern="^(gamma_zwitterion|zwitterion_nterm|alpha_peptide|no_free_nterm)$")
    track_a_prob: float | None = None
    anc_cb_cos: float | None = None
    anc_strain_kcal: float | None = None
    md_pocket_rmsd_24ps_A: float | None = None
    md_nt_rmsd_final_24ps_A: float | None = None
    md30: dict[str, Any] = Field(default_factory=dict)
    profile: str = Field(default="balanced", pattern="^(balanced|high_spec|high_recall)$")
    ref_peptide: str = "auto"
    strict_sar_parent: bool = False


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
            store_live_3d_cache(res_a, n_confs=84, use_vina=use_vina)
            if not res_a.get("anchor_found"):
                _update_job(job_id, status="done", pct=100, message="Free N-terminal headgroup blocked; Stage B MD skipped.", result=res_a)
                return

            def cb_b(p: int, m: str):
                _update_job(job_id, pct=20 + int(p * 0.80), message=f"[Stage B GPU MD] {m}")

            res_b = run_stage_b_gpu_md(res_a, progress_cb=cb_b)
            store_live_3d_cache(res_b, n_confs=84, use_vina=use_vina)
            _update_job(job_id, status="done", pct=100, message="Stage A + Stage B GPU explicit-water MD complete.", result=res_b)
        else:
            def cb_a(p: int, m: str):
                _update_job(job_id, pct=p, message=m)

            res_a = run_stage_a_filter(smiles, label=label, n_confs=84, use_vina=use_vina, progress_cb=cb_a)
            store_live_3d_cache(res_a, n_confs=84, use_vina=use_vina)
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
            "md30_benchmark_n": len(lib.md30_rows),
        },
        "threshold_profiles": list(MD30_PROFILES.keys()),
        "default_profile": "balanced",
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


def _reeval_p15_row(rec: dict[str, Any], profile: str, strict_sar_parent: bool) -> dict[str, Any]:
    if profile == "balanced" and not strict_sar_parent:
        return rec
    verdict = evaluate_four_lights(
        rec["anc_cb_cos"],
        rec["anc_strain_kcal"],
        rec["md_pocket_rmsd_A"],
        rec["md_nt_rmsd_final"],
        anchor_type=rec["anchor_type"],
        md30=rec.get("md30"),
        pair_delta=rec.get("pair_delta"),
        track_a_prob=rec.get("oof_prob_2d"),
        profile=profile,
        strict_sar_parent=strict_sar_parent,
    )
    out = dict(rec)
    out["verdict"] = verdict
    out["comp2"] = verdict["comp2"]
    out["comp3"] = verdict["comp3"]
    out["comp30_full"] = verdict["comp30_full"]
    return out


@router.get("/library")
def get_library(
    profile: str = Query(default="balanced", pattern="^(balanced|high_spec|high_recall)$"),
    strict_sar_parent: bool = Query(default=False),
):
    lib = get_3d_library()
    if profile == "balanced" and not strict_sar_parent:
        p15_rows = lib.p15_rows
        md30_rows = lib.md30_rows
    else:
        p15_rows = [_reeval_p15_row(r, profile, strict_sar_parent) for r in lib.p15_rows]
        by_tag = {r["cliff_tag"]: r for r in p15_rows}
        md30_rows = []
        for mr in lib.md30_rows:
            matched = by_tag.get(mr["cliff_tag"])
            if matched:
                copy_m = dict(mr)
                copy_m["verdict"] = matched["verdict"]
                md30_rows.append(copy_m)
            else:
                md30_rows.append(mr)
    return {
        "ok": True,
        "profile": profile,
        "strict_sar_parent": strict_sar_parent,
        "p15_cliff": p15_rows,
        "p1_docking": lib.p1_rows,
        "p15_report": lib.report,
        "md30_benchmark": md30_rows,
        "md30_report": lib.md30_report,
        "threshold_config": get_threshold_config(profile),
    }


@router.post("/evaluate-md30")
def evaluate_md30_endpoint(req: EvaluateMD30Request):
    """Evaluate 30 ns x 3 MD metrics + Layer-2 comp2/comp3 + Layer-3B SAR Delta using KokumiLei calibrated thresholds."""
    lib = get_3d_library()
    ref_name, ref_md30 = lib.get_reference_md30(req.ref_peptide, residue_len=req.residue_len)
    pair_delta = evaluate_matched_pair_delta(
        req.md30,
        ref_md30_raw=ref_md30,
        ref_name=ref_name,
        cand_name=req.sample_id,
    )
    verdict = evaluate_four_lights(
        req.anc_cb_cos,
        req.anc_strain_kcal,
        req.md_pocket_rmsd_24ps_A,
        req.md_nt_rmsd_final_24ps_A,
        anchor_type=req.anchor_type,
        md30=req.md30,
        pair_delta=pair_delta,
        track_a_prob=req.track_a_prob,
        profile=req.profile,
        strict_sar_parent=req.strict_sar_parent,
    )
    return {
        "ok": True,
        "profile": req.profile,
        "ref_peptide": ref_name,
        "verdict": verdict,
        "pair_delta": pair_delta,
    }


@router.get("/library/cliff/{cliff_tag}")
def get_precomputed_cliff(
    cliff_tag: str,
    profile: str = Query(default="balanced", pattern="^(balanced|high_spec|high_recall)$"),
    strict_sar_parent: bool = Query(default=False),
):
    lib = get_3d_library()
    rec = lib.p15_by_tag.get(cliff_tag)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Precomputed cliff entry '{cliff_tag}' not found.")
    rec_eff = _reeval_p15_row(rec, profile, strict_sar_parent)
    return {"ok": True, "result": lib.build_precomputed_result(rec_eff)}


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

    # Check instant precomputed P1.5 benchmark or live session cache match when allowed
    if req.prefer_precomputed:
        pre = lookup_cached_3d(
            smiles,
            stage=req.stage,
            n_confs=84,
            use_vina=bool(req.use_vina and caps["vina_local"]),
            prefer_precomputed=True,
        )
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


# ==================== STREAMING BATCH FUNNEL (STAGE A -> OPTIONAL TOP-K STAGE B) ====================

def _prune_old_batch_jobs() -> None:
    if len(_BATCH_JOBS) <= _MAX_BATCH_JOBS:
        return
    ordered = sorted(_BATCH_JOBS.items(), key=lambda kv: kv[1]["created_at"])
    for bid, _ in ordered[:-_MAX_BATCH_JOBS]:
        _BATCH_JOBS.pop(bid, None)


def _batch_stage_a_worker(batch_id: str) -> None:
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(batch_id)
        if job is None:
            return
        raw_items = list(job["raw_items"])
        n_confs = int(job["n_confs"])
        use_vina = bool(job["use_vina"])
        prefer_precomputed = bool(job["prefer_precomputed"])
        cancel_ev: threading.Event = job["cancel_event"]

    compute_times: list[float] = []

    for idx, meta in enumerate(raw_items):
        if cancel_ev.is_set():
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    for rem in range(idx, len(raw_items)):
                        if _BATCH_JOBS[batch_id]["items"][rem]["status"] == "queued":
                            _BATCH_JOBS[batch_id]["items"][rem]["status"] = "cancelled"
                    _BATCH_JOBS[batch_id]["status"] = "cancelled"
                    _BATCH_JOBS[batch_id]["current_label"] = ""
                    _BATCH_JOBS[batch_id]["eta_s"] = 0.0
            return

        with _BATCH_LOCK:
            if batch_id not in _BATCH_JOBS:
                return
            _BATCH_JOBS[batch_id]["items"][idx]["status"] = "running_a"
            _BATCH_JOBS[batch_id]["current_label"] = meta["label"]

        # 1. Instant cache hit (28-peptide precomputed library or live session cache)
        cached = lookup_cached_3d(
            meta["smiles"],
            stage="stage_a",
            n_confs=n_confs,
            use_vina=use_vina,
            prefer_precomputed=prefer_precomputed,
        )
        if cached is not None:
            done_status = "done_b" if (cached.get("stage_b") is not None and cached.get("explicit_water") is not None) else "done_a"
            summary = summarize_3d_batch_item(meta, cached, status=done_status)
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx] = summary
                    bj["full_results"][idx] = cached
                    bj["n_done"] += 1
                    bj["n_cached"] += 1
                    rem_n = bj["n_total"] - bj["n_done"]
                    avg_t = (sum(compute_times) / len(compute_times)) if compute_times else (1.8 if n_confs <= 48 else 3.2)
                    bj["eta_s"] = round(rem_n * avg_t, 1)
            continue

        # 2. Live multithreaded RDKit Stage A filter
        t0 = time.perf_counter()
        try:
            res_a = run_stage_a_filter(
                meta["smiles"],
                label=meta["label"],
                n_confs=n_confs,
                use_vina=use_vina,
            )
            store_live_3d_cache(res_a, n_confs=n_confs, use_vina=use_vina)
            compute_times.append(time.perf_counter() - t0)
            summary = summarize_3d_batch_item(meta, res_a, status="done_a")
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx] = summary
                    bj["full_results"][idx] = res_a
                    bj["n_done"] += 1
                    rem_n = bj["n_total"] - bj["n_done"]
                    avg_t = sum(compute_times) / len(compute_times)
                    bj["eta_s"] = round(rem_n * avg_t, 1)
        except Exception as exc:
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx] = summarize_3d_batch_item(meta, None, status="error", error=str(exc))
                    bj["n_done"] += 1
                    bj["n_errors"] += 1

    with _BATCH_LOCK:
        if batch_id in _BATCH_JOBS:
            bj = _BATCH_JOBS[batch_id]
            bj["status"] = "cancelled" if cancel_ev.is_set() else "done"
            bj["current_label"] = ""
            bj["eta_s"] = 0.0


def _batch_stage_b_worker(batch_id: str, item_indices: list[int]) -> None:
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(batch_id)
        if job is None:
            return
        cancel_ev: threading.Event = job["stage_b_cancel_event"]

    md_times: list[float] = []
    n_total_b = len(item_indices)

    for pos, idx in enumerate(item_indices):
        if cancel_ev.is_set():
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    for rem_idx in item_indices[pos:]:
                        if bj["items"][rem_idx]["status"] == "queued_b":
                            bj["items"][rem_idx]["status"] = "done_a"
                    bj["stage_b_queue"]["status"] = "cancelled"
                    bj["stage_b_queue"]["current_label"] = ""
                    bj["stage_b_queue"]["eta_s"] = 0.0
                    bj["stage_b_queue"]["item_message"] = "Stage B queue cancelled."
            return

        with _BATCH_LOCK:
            if batch_id not in _BATCH_JOBS:
                return
            bj = _BATCH_JOBS[batch_id]
            meta = bj["raw_items"][idx]
            stage_a_res = bj["full_results"].get(idx)
            bj["items"][idx]["status"] = "running_b"
            bj["stage_b_queue"]["current_label"] = meta["label"]
            bj["stage_b_queue"]["current_index"] = idx
            bj["stage_b_queue"]["item_pct"] = 5
            bj["stage_b_queue"]["item_message"] = f"Preparing Stage B explicit-water MD for {meta['label']}..."

        if not stage_a_res or not stage_a_res.get("anchor_found"):
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx]["status"] = "done_a"
                    bj["stage_b_queue"]["n_done"] += 1
            continue

        # Already has Stage B + explicit water (e.g. P1.5 cache or live cache)
        cached_b = lookup_cached_3d(meta["smiles"], stage="stage_b_md", prefer_precomputed=True)
        if cached_b is not None and cached_b.get("explicit_water") is not None:
            summary = summarize_3d_batch_item(meta, cached_b, status="done_b")
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx] = summary
                    bj["full_results"][idx] = cached_b
                    bj["stage_b_queue"]["n_done"] += 1
                    rem_b = n_total_b - bj["stage_b_queue"]["n_done"]
                    avg_b = (sum(md_times) / len(md_times)) if md_times else 75.0
                    bj["stage_b_queue"]["eta_s"] = round(rem_b * avg_b, 1)
            continue

        t0 = time.perf_counter()
        try:
            def _cb_b(pct: int, msg: str, _lbl: str = meta["label"]):
                with _BATCH_LOCK:
                    if batch_id in _BATCH_JOBS:
                        q = _BATCH_JOBS[batch_id]["stage_b_queue"]
                        q["item_pct"] = pct
                        q["item_message"] = f"[{_lbl}] {msg}"

            res_b = run_stage_b_gpu_md(stage_a_res, progress_cb=_cb_b)
            store_live_3d_cache(res_b)
            md_times.append(time.perf_counter() - t0)
            summary = summarize_3d_batch_item(meta, res_b, status="done_b")
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx] = summary
                    bj["full_results"][idx] = res_b
                    bj["stage_b_queue"]["n_done"] += 1
                    bj["stage_b_queue"]["item_pct"] = 100
                    rem_b = n_total_b - bj["stage_b_queue"]["n_done"]
                    avg_b = sum(md_times) / len(md_times)
                    bj["stage_b_queue"]["eta_s"] = round(rem_b * avg_b, 1)
        except Exception as exc:
            with _BATCH_LOCK:
                if batch_id in _BATCH_JOBS:
                    bj = _BATCH_JOBS[batch_id]
                    bj["items"][idx]["status"] = "done_a"
                    bj["items"][idx]["error"] = f"Stage B MD error: {exc}"
                    bj["stage_b_queue"]["n_done"] += 1
                    bj["stage_b_queue"]["n_errors"] += 1

    with _BATCH_LOCK:
        if batch_id in _BATCH_JOBS:
            q = _BATCH_JOBS[batch_id]["stage_b_queue"]
            q["status"] = "cancelled" if cancel_ev.is_set() else "done"
            q["current_label"] = ""
            q["current_index"] = None
            q["eta_s"] = 0.0
            q["item_pct"] = 100


def _start_batch_job(
    parsed: dict[str, Any],
    n_confs: int,
    use_vina: bool,
    prefer_precomputed: bool,
    source_name: str = "batch",
) -> dict[str, Any]:
    caps = detect_capabilities()
    eff_vina = bool(use_vina and caps["vina_local"])
    batch_id = uuid.uuid4().hex[:12]
    raw_items = parsed["items"]
    summaries = [summarize_3d_batch_item(m, None, status="queued") for m in raw_items]
    cancel_ev = threading.Event()
    sb_cancel_ev = threading.Event()

    with _BATCH_LOCK:
        _BATCH_JOBS[batch_id] = {
            "batch_id": batch_id,
            "source_name": source_name,
            "status": "running",
            "created_at": time.time(),
            "n_submitted": parsed["n_submitted"],
            "n_total": parsed["n_unique"],
            "n_duplicates_removed": parsed["n_duplicates_removed"],
            "parse_errors": parsed["parse_errors"],
            "n_done": 0,
            "n_cached": 0,
            "n_errors": 0,
            "eta_s": round(parsed["n_unique"] * (1.8 if n_confs <= 48 else 3.2), 1),
            "current_label": "",
            "n_confs": n_confs,
            "use_vina": eff_vina,
            "prefer_precomputed": prefer_precomputed,
            "raw_items": raw_items,
            "items": summaries,
            "full_results": {},
            "cancel_event": cancel_ev,
            "stage_b_cancel_event": sb_cancel_ev,
            "stage_b_queue": {
                "status": "idle",
                "n_total": 0,
                "n_done": 0,
                "n_errors": 0,
                "eta_s": 0.0,
                "current_label": "",
                "current_index": None,
                "item_pct": 0,
                "item_message": "",
            },
        }
        _prune_old_batch_jobs()

    worker = threading.Thread(target=_batch_stage_a_worker, args=(batch_id,), daemon=True)
    worker.start()
    return {
        "ok": True,
        "batch_id": batch_id,
        "status": "running",
        "n_submitted": parsed["n_submitted"],
        "n_total": parsed["n_unique"],
        "n_duplicates_removed": parsed["n_duplicates_removed"],
        "parse_errors": parsed["parse_errors"],
    }


@router.post("/batch/jobs")
def create_3d_batch_job(req: Batch3DRequest):
    try:
        items_dicts = [it.model_dump() for it in req.items] if req.items else None
        parsed = parse_3d_batch_inputs(
            text=req.text,
            structured_items=items_dicts,
            max_items=MAX_3D_BATCH,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _start_batch_job(
        parsed,
        n_confs=req.n_confs,
        use_vina=req.use_vina,
        prefer_precomputed=req.prefer_precomputed,
        source_name="dual_track_transfer" if req.items else "text_batch",
    )


@router.post("/batch/upload")
async def upload_3d_batch_job(
    file: UploadFile | None = File(default=None),
    text: str = Form(default=""),
    n_confs: int = Form(default=48),
    use_vina: bool = Form(default=False),
    prefer_precomputed: bool = Form(default=True),
):
    n_confs = max(24, min(120, int(n_confs)))
    fbytes = await file.read() if file is not None else None
    fname = file.filename if file is not None else None
    try:
        parsed = parse_3d_batch_inputs(
            text=text,
            filename=fname,
            file_bytes=fbytes,
            max_items=MAX_3D_BATCH,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _start_batch_job(
        parsed,
        n_confs=n_confs,
        use_vina=use_vina,
        prefer_precomputed=prefer_precomputed,
        source_name=fname or "batch_upload",
    )


@router.get("/batch/jobs/{batch_id}")
def get_3d_batch_job(batch_id: str):
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        if bj is None:
            raise HTTPException(status_code=404, detail=f"3D batch job '{batch_id}' not found or expired.")
        return {
            "ok": True,
            "batch_id": bj["batch_id"],
            "source_name": bj["source_name"],
            "status": bj["status"],
            "n_submitted": bj["n_submitted"],
            "n_total": bj["n_total"],
            "n_duplicates_removed": bj["n_duplicates_removed"],
            "parse_errors": bj["parse_errors"],
            "n_done": bj["n_done"],
            "n_cached": bj["n_cached"],
            "n_errors": bj["n_errors"],
            "eta_s": bj["eta_s"],
            "current_label": bj["current_label"],
            "n_confs": bj["n_confs"],
            "use_vina": bj["use_vina"],
            "stage_b_queue": dict(bj["stage_b_queue"]),
            "items": list(bj["items"]),
        }


@router.get("/batch/jobs/{batch_id}/item/{idx}")
def get_3d_batch_item(batch_id: str, idx: int):
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        if bj is None:
            raise HTTPException(status_code=404, detail=f"3D batch job '{batch_id}' not found.")
        res = bj["full_results"].get(idx)
        if res is None:
            raise HTTPException(status_code=404, detail=f"Batch item #{idx} has not completed yet.")
        return {"ok": True, "index": idx, "result": res}


@router.get("/batch/jobs/{batch_id}/item/{idx}/download")
def download_3d_batch_item(batch_id: str, idx: int, fmt: str = Query(default="pdb", pattern="^(pdb|sdf)$")):
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        res = bj["full_results"].get(idx) if bj else None
    if res is None:
        raise HTTPException(status_code=404, detail="Completed 3D batch item not found.")
    fname = _safe_filename(f"KokumiLei_5K5S_{res.get('label', f'item_{idx}')}")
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


@router.post("/batch/jobs/{batch_id}/cancel")
def cancel_3d_batch_job(batch_id: str):
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        if bj is None:
            raise HTTPException(status_code=404, detail=f"3D batch job '{batch_id}' not found.")
        if bj["status"] == "running":
            bj["cancel_event"].set()
        if bj["stage_b_queue"]["status"] == "running":
            bj["stage_b_cancel_event"].set()
        return {"ok": True, "batch_id": batch_id, "message": "Cancellation requested."}


@router.post("/batch/jobs/{batch_id}/stage-b")
def queue_3d_batch_stage_b(batch_id: str, req: BatchStageBRequest):
    caps = detect_capabilities()
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        if bj is None:
            raise HTTPException(status_code=404, detail=f"3D batch job '{batch_id}' not found.")
        if bj["status"] == "running":
            raise HTTPException(status_code=400, detail="请等待当前 Stage A 批量初筛完成或先停止剩余任务，再提交 Stage B 队列。")
        if bj["stage_b_queue"]["status"] == "running":
            raise HTTPException(status_code=400, detail="Stage B GPU 队列正在运行中，请等待完成或先取消。")

        valid_indices: list[int] = []
        need_gpu = False
        for idx in sorted(set(req.item_indices)):
            if 0 <= idx < bj["n_total"]:
                res = bj["full_results"].get(idx)
                it = bj["items"][idx]
                if res and res.get("anchor_found") and not it["has_explicit_water"]:
                    valid_indices.append(idx)
                    if lookup_cached_3d(it["smiles"], stage="stage_b_md", prefer_precomputed=True) is None:
                        need_gpu = True

        if not valid_indices:
            raise HTTPException(status_code=400, detail="未选中可运行 Stage B MD 的候选（需已通过 Stage A 锚定检测且尚未包含显式水结果）。")
        if need_gpu and not caps["stage_b_gpu_md"]:
            raise HTTPException(status_code=400, detail=caps["md_status_note"])

        for idx in valid_indices:
            bj["items"][idx]["status"] = "queued_b"

        bj["stage_b_cancel_event"] = threading.Event()
        bj["stage_b_queue"] = {
            "status": "running",
            "n_total": len(valid_indices),
            "n_done": 0,
            "n_errors": 0,
            "eta_s": round(len(valid_indices) * 75.0, 1),
            "current_label": "",
            "current_index": None,
            "item_pct": 0,
            "item_message": f"Queued {len(valid_indices)} leads for Stage B GPU explicit-water MD...",
        }

    worker = threading.Thread(target=_batch_stage_b_worker, args=(batch_id, valid_indices), daemon=True)
    worker.start()
    return {"ok": True, "batch_id": batch_id, "queued_count": len(valid_indices), "indices": valid_indices}


@router.get("/batch/jobs/{batch_id}/export")
def export_3d_batch_job(batch_id: str, fmt: str = Query(default="xlsx", pattern="^(xlsx|csv)$")):
    with _BATCH_LOCK:
        bj = _BATCH_JOBS.get(batch_id)
        if bj is None:
            raise HTTPException(status_code=404, detail=f"3D batch job '{batch_id}' not found.")
        items = list(bj["items"])
        src = bj["source_name"]

    fname = _safe_filename(f"KokumiLei_3D_Batch_{src}")
    if fmt == "csv":
        return Response(
            content=export_3d_batch_csv(items),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{fname}.csv"'},
        )
    return Response(
        content=export_3d_batch_xlsx(items),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{fname}.xlsx"'},
    )
