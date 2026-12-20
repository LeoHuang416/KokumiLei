"""End-to-end smoke, numerical parity, and live HTTP API tests for KokumiLei (zero extra test deps)."""
from __future__ import annotations

import csv
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from rdkit import Chem  # noqa: E402

import app as web_app  # noqa: E402
from core.features import (  # noqa: E402
    INTENSIVE_FEATURE_NAMES,
    PHYSCHEM_NAMES,
    POS_FEATURE_NAMES,
    POS_SIDECHAIN_NAMES,
    extract_all_features,
    extract_features,
    intensive_features_from_arrays,
    sidechain_pos_from_array,
)
from core.peptide_parser import parse_peptide  # noqa: E402
from models.refit_models import refit_all  # noqa: E402


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_get(url: str) -> tuple[int, bytes]:
    with urllib.request.urlopen(url, timeout=15) as resp:
        return resp.status, resp.read()


def _http_post_json(url: str, payload: dict) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, resp.read()


def _http_post_multipart(url: str, field: str, filename: str, content: bytes) -> tuple[int, bytes]:
    boundary = "----KokumiLeiTestBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.status, resp.read()


def test_peptide_parser_parity():
    ok = 0
    with (ROOT / "data" / "casr_clean.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if "β-Asp" in r["sample_id"]:
                continue
            p, _ = parse_peptide(r["residues"], gamma_sites=r["gamma_sites"], d_sites=r["d_sites"])
            ref = Chem.MolToSmiles(Chem.MolFromSmiles(r["isomeric_smiles"]), isomericSmiles=True)
            assert p.isomeric_smiles == ref, f"Mismatch on {r['sample_id']}: {p.isomeric_smiles} != {ref}"
            ok += 1
    assert ok == 112, f"Expected 112 exact stereochemical matches, got {ok}"
    print(f"[PASS] Peptide parser stereochemical parity: {ok}/112 exact")


def test_gamma_glu_smarts_no_gln_false_positive():
    g_idx = PHYSCHEM_NAMES.index("gamma_glu_motif")
    cases = [
        ("VQ", "", 0),
        ("NGGLQ", "", 0),
        ("EVQ", "1", 1),
        ("EP", "1", 1),
        ("EEEY", "1|2|3", 3),
        ("VNHT", "", 0),
    ]
    for seq, gsites, expected in cases:
        p, _ = parse_peptide(seq, gamma_sites=gsites)
        xp, _, _ = extract_features([p.isomeric_smiles])
        got = int(xp[0, g_idx])
        assert got == expected, f"gamma_glu_motif mismatch on {seq} (gamma={gsites}): got {got}, expected {expected}"
    print("[PASS] gamma_glu_motif SMARTS regression: 0 C-terminal Gln false positives")


def test_position_aware_features_smiles_native():
    assert len(POS_FEATURE_NAMES) == 36
    p_evg, _ = parse_peptide("EVG", gamma_sites="1")
    p_evi, _ = parse_peptide("EVI", gamma_sites="1")
    p_evw, _ = parse_peptide("EVW", gamma_sites="1")
    p_vnht, _ = parse_peptide("VNHT")
    glyco = "CC(C)[C@H](NC(=O)CC[C@H](NC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O)C(=O)O)C(=O)NCC(=O)O"
    x_phys, x_pos, x_fp, _ = extract_all_features([p_evg.isomeric_smiles, p_evi.isomeric_smiles, p_evw.isomeric_smiles, p_vnht.isomeric_smiles, glyco])
    assert x_phys.shape == (5, 23) and x_pos.shape == (5, 36) and x_fp.shape == (5, 512)
    assert not np.any(np.isnan(x_pos)) and not np.any(np.isinf(x_pos))
    idx_p3_br = POS_FEATURE_NAMES.index("pos_p3_sc_branch")
    idx_p3_ar = POS_FEATURE_NAMES.index("pos_p3_sc_arom")
    idx_n_res = POS_FEATURE_NAMES.index("pos_chain_len")
    assert x_pos[1, idx_p3_br] >= 1.0 and x_pos[0, idx_p3_br] == 0.0  # g-EVI branched at P3 vs g-EVG
    assert x_pos[2, idx_p3_ar] == 9.0 and x_pos[0, idx_p3_ar] == 0.0  # g-EVW Trp indole (9 arom atoms) at P3 vs g-EVG
    assert x_pos[3, idx_n_res] == 4.0 and x_pos[4, idx_n_res] == 3.0  # VNHT=4 aa, N-Glc-gEVG=3 aa
    print("[PASS] SMILES-native 36-dim position-aware features verified (zero NaN, exact P2/P3 cliff resolution)")


def test_refit_numerical_parity():
    orig_a = joblib.load(ROOT / "models" / "casr_model.joblib")
    orig_q = joblib.load(ROOT / "models" / "casr_pec50_model.joblib")
    orig_b = joblib.load(ROOT / "models" / "sensory_pu_model.joblib")
    refit_all()
    new_a = joblib.load(ROOT / "models" / "casr_model.joblib")
    new_q = joblib.load(ROOT / "models" / "casr_pec50_model.joblib")
    new_b = joblib.load(ROOT / "models" / "sensory_pu_model.joblib")

    assert new_b["model_name"] == "PU_Deconfounded_DualStratum"
    assert len(POS_SIDECHAIN_NAMES) == 32 and len(INTENSIVE_FEATURE_NAMES) == 28

    with (ROOT / "data" / "casr_clean.csv").open("r", encoding="utf-8-sig", newline="") as f:
        sample_rows = list(csv.DictReader(f))[:20]
    sample_smiles = [r["isomeric_smiles"] for r in sample_rows]
    sample_res = [r["residues"] for r in sample_rows]

    x_p, x_pos, x_f, _ = extract_all_features(sample_smiles)
    x_59 = np.hstack([x_p, x_pos])
    x_571 = np.hstack([x_p, x_pos, x_f])
    x_pos_sc = sidechain_pos_from_array(x_pos)
    x_int = intensive_features_from_arrays(x_p, x_pos, sample_res)

    da = float(np.max(np.abs(orig_a["model"].predict_proba(x_571)[:, 1] - new_a["model"].predict_proba(x_571)[:, 1])))
    dq = float(np.max(np.abs(orig_q["model"].predict(x_59) - new_q["model"].predict(x_59))))
    db_g = float(np.max(np.abs(
        np.mean([e.predict_proba(x_pos_sc)[:, 1] for e in orig_b["gamma_estimators"]], axis=0)
        - np.mean([e.predict_proba(x_pos_sc)[:, 1] for e in new_b["gamma_estimators"]], axis=0)
    )))
    db_a = float(np.max(np.abs(
        np.mean([e.predict_proba(x_int)[:, 1] for e in orig_b["alpha_estimators"]], axis=0)
        - np.mean([e.predict_proba(x_int)[:, 1] for e in new_b["alpha_estimators"]], axis=0)
    )))
    du_g = float(np.max(np.abs(orig_b["u_ref_gamma"] - new_b["u_ref_gamma"])))
    du_a = float(np.max(np.abs(orig_b["u_ref_alpha"] - new_b["u_ref_alpha"])))
    assert np.array_equal(orig_b["u_ref_gamma_lens"], new_b["u_ref_gamma_lens"])
    assert np.array_equal(orig_b["u_ref_alpha_lens"], new_b["u_ref_alpha_lens"])
    assert max(da, dq, db_g, db_a, du_g, du_a) < 1e-6, f"Refit drift: da={da}, dq={dq}, db_g={db_g}, db_a={db_a}, du_g={du_g}, du_a={du_a}"
    print(f"[PASS] Refit numerical parity: Track A={da:.8f}, pEC50={dq:.8f}, Track B-gamma={db_g:.8f}, Track B-alpha={db_a:.8f}")


def test_live_http_server():
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    config = uvicorn.Config(web_app.app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait until ready
    for _ in range(50):
        try:
            st, _ = _http_get(f"{base}/api/health")
            if st == 200:
                break
        except Exception:
            time.sleep(0.15)
    else:
        raise RuntimeError("Uvicorn test server failed to start")

    try:
        for path in ("/", "/static/styles.css", "/static/i18n.js", "/static/app.js",
                     "/api/health", "/api/methods", "/api/conjugate/roadmap",
                     "/api/template?fmt=csv", "/api/template?fmt=fasta"):
            st, body = _http_get(base + path)
            assert st == 200 and len(body) > 20, f"GET {path} failed"

        for seq in ("γ-EVG", "g-Glu-Val-Gly", "GSH", "g-dE-V-G", "E[Nva]G", "gE-gE-gE-Y"):
            st, body = _http_post_json(f"{base}/api/parse", {"mode": "sequence", "sequence": seq})
            assert st == 200 and json.loads(body)["ok"], f"Parse failed for {seq}"

        st, body = _http_post_json(
            f"{base}/api/predict",
            {"mode": "sequence", "sequence": "EAG", "gamma_sites": [1], "include_svg": True},
        )
        assert st == 200
        p = json.loads(body)["prediction"]
        assert p["tier"] == "Tier1_DualTrack_HighPriority", p["tier"]
        assert p["track_a"]["pred_pec50"] is not None and p["track_a"]["pred_pec50"] > 5.5, p["track_a"]
        assert p["track_b"]["branch"] == "B_gamma_posSC32_matched", p["track_b"]
        assert p["track_b"]["length_matched_bg_n"] == 250, p["track_b"]
        assert "<svg" in p["svg"]

        # Verify US7615244B2 curated positive (VNHT) & conditional negative (VQ)
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "VNHT", "include_svg": False})
        assert st == 200
        p_vnht = json.loads(body)["prediction"]
        assert p_vnht["tier"] == "Confirmed_Sensory_Positive", p_vnht["tier"]
        assert p_vnht["track_b"]["branch"] == "B_alpha_intensive28_lenmatched", p_vnht["track_b"]
        assert "US7615244B2" in p_vnht["evidence"]["dois"], p_vnht["evidence"]

        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "VQ", "include_svg": False})
        assert st == 200
        p_vq = json.loads(body)["prediction"]
        assert p_vq["tier"] == "Confirmed_Sensory_Cond_Negative", p_vq["tier"]
        assert p_vq["physchem_brief"]["gamma_glu_motif"] == 0.0

        # Verify newly curated patent entries (US8147892B2 hGSH, US20110104351A1 S-Me-GSH & S-Me-GSH-SO cliff, US8420144B2 g-E[tLeu]G)
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "hGSH", "include_svg": False})
        assert st == 200 and json.loads(body)["prediction"]["tier"] == "Confirmed_Sensory_Positive"
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "S-methyl-GSH", "include_svg": False})
        assert st == 200 and json.loads(body)["prediction"]["tier"] == "Confirmed_Sensory_Positive"
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "g-E[Cys(SMe)(O)]G", "include_svg": False})
        assert st == 200 and json.loads(body)["prediction"]["tier"] == "Confirmed_Sensory_Cond_Negative"
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "g-E[tLeu]G", "include_svg": False})
        assert st == 200 and json.loads(body)["prediction"]["evidence"]["code"] == "casr_active_tested"

        # Verify Deconfounded B-alpha promotes LPGD into High Sensory PU (Top-15%), and SEEK triggers Borderline-AD CaSR Lead
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "LPGD", "include_svg": False})
        assert st == 200
        p_lpgd = json.loads(body)["prediction"]
        assert p_lpgd["tier"] == "Tier2_SensoryPU_High_CheckCaSR", p_lpgd
        assert p_lpgd["track_b"]["branch"] == "B_alpha_intensive28_lenmatched" and p_lpgd["track_a"]["ad_light"] == "amber"
        assert p_lpgd["track_a"]["pred_pec50"] is None  # Only displayed in green in-domain AD

        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "SEEK", "include_svg": False})
        assert st == 200
        p_seek = json.loads(body)["prediction"]
        assert p_seek["tier"] == "Tier2_BorderlineAD_CaSR_Lead", p_seek
        assert p_seek["track_a"]["ad_light"] == "amber" and p_seek["track_a"]["pred_pec50"] is None

        # Verify out-of-domain long peptide suppresses quantitative pEC50 (red AD)
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "EWVPVTK", "include_svg": False})
        assert st == 200
        p_long = json.loads(body)["prediction"]
        assert p_long["track_a"]["ad_light"] == "red" and p_long["track_a"]["pred_pec50"] is None

        # Verify Track B α vs γ automatic separation, stratum-matched similarity, and deconfounded γ calibration
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "EVG", "include_svg": False})
        assert st == 200
        p_aevg = json.loads(body)["prediction"]
        assert p_aevg["track_b"]["stratum"] == "alpha" and p_aevg["track_b"]["branch"] == "B_alpha_intensive28_lenmatched"
        assert p_aevg["track_b"]["ad_tanimoto"] < 0.65, f"α-EVG leaked γ-EVG similarity: {p_aevg['track_b']}"
        assert p_aevg["track_b"]["ad_tanimoto_all"] > 0.70  # confirms raw mixed similarity was higher before fix

        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "γ-EVG", "include_svg": False})
        p_gevg = json.loads(body)["prediction"]
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "γ-EVW", "include_svg": False})
        p_gevw = json.loads(body)["prediction"]
        assert p_gevg["track_b"]["stratum"] == "gamma" and p_gevw["track_b"]["stratum"] == "gamma"
        assert p_gevg["track_b"]["sensory_pu_score"] > 0.80 and p_gevw["track_b"]["sensory_pu_score"] < 0.35, (p_gevg["track_b"], p_gevw["track_b"])
        assert p_gevg["track_b"]["sensory_pct"] > 0.95 and p_gevw["track_b"]["sensory_pct"] < 0.85, (p_gevg["track_b"], p_gevw["track_b"])

        # Verify glycopeptide SMILES prediction (N-Glc-γ-EVG)
        glyco = "CC(C)[C@H](NC(=O)CC[C@H](NC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O)C(=O)O)C(=O)NCC(=O)O"
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "smiles", "smiles": glyco, "label": "N-Glc-gEVG"})
        p_gly = json.loads(body)["prediction"]
        assert st == 200 and "<svg" in p_gly["svg"]
        assert p_gly["track_b"]["stratum"] == "gamma" and p_gly["track_b"]["query_len_used"] == 3

        sample_bytes = (ROOT / "data" / "sample_batch.csv").read_bytes()
        st, body = _http_post_multipart(f"{base}/api/batch", "file", "sample_batch.csv", sample_bytes)
        assert st == 200
        b = json.loads(body)
        assert b["n_success"] == 10 and b["n_errors"] == 0, b
        assert sum(b["stratum_counts"].values()) == 10 and b["stratum_counts"]["gamma"] >= 1 and b["stratum_counts"]["alpha"] >= 1
        assert b["tier_counts"].get("Tier1_DualTrack_HighPriority", 0) >= 1
        assert b["tier_counts"].get("Tier2_BorderlineAD_CaSR_Lead", 0) >= 1

        st, xbytes = _http_post_json(f"{base}/api/export", {"format": "xlsx", "results": b["results"]})
        assert st == 200 and len(xbytes) > 4000
        st, cbytes = _http_post_json(f"{base}/api/export", {"format": "csv", "results": b["results"]})
        assert st == 200 and b"track_b_stratum" in cbytes and b"track_b_within_stratum_pct" in cbytes
        assert b"Tier1_DualTrack_HighPriority" in cbytes and b"Tier2_BorderlineAD_CaSR_Lead" in cbytes

        # Verify P1 / P1.5 3D Physical Filter endpoints (capabilities, precomputed library, explicit water, async jobs, PDB/SDF export)
        with urllib.request.urlopen(f"{base}/api/3d/capabilities") as r:
            c3 = json.loads(r.read())
            assert c3["ok"] and c3["capabilities"]["stage_a_rdkit"] and c3["capabilities"]["assets_ready"]
            assert c3["library_counts"]["p1_docking_n"] == 114 and c3["library_counts"]["p15_cliff_n"] == 28
            assert c3["library_counts"]["p15_water_cache_n"] == 28, c3["library_counts"]
            assert c3["library_counts"]["md30_benchmark_n"] == 28 and c3["default_profile"] == "balanced"

        with urllib.request.urlopen(f"{base}/api/3d/assets/vft-receptor") as r:
            vft_bytes = r.read()
            assert len(vft_bytes) > 200_000 and b"SER A 147" in vft_bytes

        with urllib.request.urlopen(f"{base}/api/3d/library") as r:
            lib3 = json.loads(r.read())
            assert len(lib3["p15_cliff"]) == 28 and len(lib3["p1_docking"]) == 114
            assert len(lib3["md30_benchmark"]) == 28 and "threshold_config" in lib3
            cached_tags = {row["cliff_tag"] for row in lib3["p15_cliff"] if row.get("has_water_cache")}
            assert len(cached_tags) == 28, f"Expected 28 cached water trajectories, got {len(cached_tags)}"

        with urllib.request.urlopen(f"{base}/api/3d/library?profile=high_spec&strict_sar_parent=true") as r:
            lib3_hs = json.loads(r.read())
            assert lib3_hs["profile"] == "high_spec" and lib3_hs["strict_sar_parent"] is True
            assert len(lib3_hs["md30_benchmark"]) == 28

        with urllib.request.urlopen(f"{base}/api/3d/library/cliff/cliff_18?profile=high_spec") as r:
            c18_hs = json.loads(r.read())["result"]
            assert c18_hs["verdict"]["profile"] == "high_spec" and c18_hs["verdict"]["final_light"] == "amber"

        # Verify POST /api/3d/evaluate-md30 endpoint (rescue g-EM, catch g-EMG, QC downgrade beta-Ala)
        st, body = _http_post_json(
            f"{base}/api/3d/evaluate-md30",
            {
                "sample_id": "g-EM",
                "residue_len": 2,
                "anc_cb_cos": 0.837,
                "anc_strain_kcal": 2.227,
                "md_pocket_rmsd_24ps_A": 1.12,
                "md30": {
                    "n_reps": 3,
                    "md30_dual_anchor_occ_mean": 0.963,
                    "md30_nt_rmsd_mean_A": 0.715,
                    "md30_pocket_rmsd_mean_A": 1.341,
                    "md30_lobe_open_mean_dA": 0.220,
                    "md30_dG_plus_strain_mean_kcal": -29.31,
                    "md30_half_drift_dG_kcal": 1.16,
                    "md30_half_drift_pkt_A": 0.032,
                },
                "profile": "balanced",
                "ref_peptide": "auto",
            },
        )
        assert st == 200
        ev_em = json.loads(body)
        assert ev_em["verdict"]["final_light"] == "green" and ev_em["verdict"]["rescued_by_md30"] is True, ev_em

        st, body = _http_post_json(
            f"{base}/api/3d/evaluate-md30",
            {
                "sample_id": "LIT-γ-Glu-Val-β-Ala",
                "residue_len": 3,
                "anc_cb_cos": 0.984,
                "anc_strain_kcal": 15.56,
                "md30": {
                    "n_reps": 3,
                    "md30_dual_anchor_occ_mean": 1.0,
                    "md30_nt_rmsd_mean_A": 0.795,
                    "md30_pocket_rmsd_mean_A": 1.315,
                    "md30_lobe_open_mean_dA": 0.428,
                    "md30_dG_plus_strain_mean_kcal": -24.95,
                    "md30_half_drift_dG_kcal": 10.51,
                    "md30_half_drift_pkt_A": 0.103,
                },
                "profile": "balanced",
                "ref_peptide": "auto",
            },
        )
        assert st == 200
        ev_ba = json.loads(body)
        assert ev_ba["verdict"]["final_light"] == "amber" and ev_ba["verdict"]["qc_pass"] is False, ev_ba

        with urllib.request.urlopen(f"{base}/api/3d/library/cliff/cliff_18") as r:
            c18 = json.loads(r.read())["result"]
            assert c18["verdict"]["verdict_code"] == "pass_all_4" and "HETATM" in c18["complex_pdb"]
            ew18 = c18.get("explicit_water")
            assert ew18 and ew18["water_model"] == "TIP3P" and ew18["n_frames"] == 13 and len(ew18["frames"]) == 13
            sbox = ew18["solvent_box"]
            assert sbox["box_shape"] == "dodecahedron" and len(sbox["polyhedron_edges"]) == 24
            assert sbox["n_waters_total"] > 10000 and len(sbox["ions"]) == sbox["n_na"] + sbox["n_cl"] and sbox["n_na"] > 0

        with urllib.request.urlopen(f"{base}/api/3d/library/cliff/cliff_02") as r:
            c02 = json.loads(r.read())["result"]
            assert c02["verdict"]["verdict_code"] == "cliff_alert"
            assert c02.get("explicit_water") and len(c02["explicit_water"]["frames"]) == 13

        with urllib.request.urlopen(f"{base}/api/3d/library/cliff/cliff_18/download?fmt=pdb") as r:
            pdb_bytes = r.read()
            assert b"HETATM" in pdb_bytes and b"SER A 147" in pdb_bytes

        # Instant cache job (γ-EVG)
        st, body = _http_post_json(f"{base}/api/3d/jobs", {"mode": "sequence", "sequence": "γ-EVG", "stage": "stage_a", "prefer_precomputed": True})
        assert st == 200
        j_cache = json.loads(body)
        assert j_cache["status"] == "done" and j_cache["instant_cache"] is True

        # Live async Stage A job on unseen Tier 1 peptide γ-EVC (fast pure RDKit path)
        st, body = _http_post_json(f"{base}/api/3d/jobs", {"mode": "sequence", "sequence": "γ-EVC", "stage": "stage_a", "use_vina": False, "prefer_precomputed": False})
        assert st == 200
        jid = json.loads(body)["job_id"]
        j_final = None
        for _ in range(90):
            time.sleep(0.25)
            with urllib.request.urlopen(f"{base}/api/3d/jobs/{jid}") as r:
                j_final = json.loads(r.read())
            if j_final["status"] in ("done", "error"):
                break
        assert j_final and j_final["status"] == "done", j_final
        assert j_final["result"]["anchor_found"] is True and j_final["result"]["stage_a"]["ens_cb_cos"] > 0.90
        with urllib.request.urlopen(f"{base}/api/3d/jobs/{jid}/download?fmt=sdf") as r:
            assert b"M  END" in r.read()

        # Blocked N-terminus glycopeptide diagnostic (no crash!)
        st, body = _http_post_json(f"{base}/api/3d/jobs", {"mode": "smiles", "smiles": glyco, "label": "N-Glc-gEVG", "stage": "stage_a", "use_vina": False, "prefer_precomputed": False})
        assert st == 200
        jid_g = json.loads(body)["job_id"]
        j_gly = None
        for _ in range(40):
            time.sleep(0.2)
            with urllib.request.urlopen(f"{base}/api/3d/jobs/{jid_g}") as r:
                j_gly = json.loads(r.read())
            if j_gly["status"] in ("done", "error"):
                break
        assert j_gly and j_gly["status"] == "done" and j_gly["result"]["verdict"]["verdict_code"] == "anchor_blocked"

        # Verify 3D Batch Funnel API: multi-line text + canonical SMILES dedup + cache hit + fast Stage A + export + >100 cap
        batch_text = "Q1,γ-EVG\nQ2,g-Glu-Val-Gly\nQ3,γ-EVC\nQ4,γ-EVW\n"
        st, body = _http_post_json(
            f"{base}/api/3d/batch/jobs",
            {"text": batch_text, "n_confs": 48, "use_vina": False, "prefer_precomputed": True},
        )
        assert st == 200
        bj0 = json.loads(body)
        assert bj0["ok"] and bj0["n_submitted"] == 4 and bj0["n_total"] == 3 and bj0["n_duplicates_removed"] == 1, bj0
        bid = bj0["batch_id"]
        b_final = None
        for _ in range(90):
            time.sleep(0.25)
            with urllib.request.urlopen(f"{base}/api/3d/batch/jobs/{bid}") as r:
                b_final = json.loads(r.read())
            if b_final["status"] in ("done", "cancelled"):
                break
        assert b_final and b_final["status"] == "done" and b_final["n_done"] == 3 and b_final["n_cached"] >= 2, b_final
        with urllib.request.urlopen(f"{base}/api/3d/batch/jobs/{bid}/item/0") as r:
            it0 = json.loads(r.read())["result"]
            assert it0["verdict"]["verdict_code"] == "pass_all_4" and it0["explicit_water"] is not None
        with urllib.request.urlopen(f"{base}/api/3d/batch/jobs/{bid}/item/1") as r:
            it1 = json.loads(r.read())["result"]
            assert it1["anchor_found"] is True and it1["stage_a"]["ens_cb_cos"] > 0.90
        with urllib.request.urlopen(f"{base}/api/3d/batch/jobs/{bid}/export?fmt=xlsx") as r:
            assert len(r.read()) > 3500
        with urllib.request.urlopen(f"{base}/api/3d/batch/jobs/{bid}/export?fmt=csv") as r:
            assert b"Cbeta Cos" in r.read()

        # Verify file upload batch endpoint (reusing sample_batch.csv -> 10 peptides)
        st, body = _http_post_multipart(f"{base}/api/3d/batch/upload", "file", "sample_batch.csv", sample_bytes)
        assert st == 200
        up_j = json.loads(body)
        assert up_j["ok"] and up_j["n_total"] == 10
        # Test immediate cancel on uploaded batch
        st, c_body = _http_post_json(f"{base}/api/3d/batch/jobs/{up_j['batch_id']}/cancel", {})
        assert st == 200 and json.loads(c_body)["ok"]

        # Verify >100 unique limit rejects cleanly with HTTP 400
        over_text = "\n".join(f"G{'A' * (i % 4 + 1)}{'VLMIFWYSCTNQDEKRH'[i % 17]}{'GPAVLIM'[i // 17]}" for i in range(105))
        try:
            _http_post_json(f"{base}/api/3d/batch/jobs", {"text": over_text, "n_confs": 48})
            raise AssertionError("Expected HTTP 400 when exceeding 100 unique batch items")
        except urllib.error.HTTPError as he:
            assert he.code == 400, he.code

        print(f"[PASS] Live HTTP server + batch screening ({b['n_success']}/10 rows, tiers={b['tier_counts']})")
        print(f"[PASS] 3D Physical Filter API + Batch Funnel (caps={c3['capabilities']['gpu_name']}, live γ-EVC Cβ={j_final['result']['stage_a']['ens_cb_cos']:.3f}, batch dedup=1, cap=100)")
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_three_tier_md30_engine_and_scripts():
    import subprocess
    import tempfile
    from core.structure3d import get_3d_library, load_md30_records
    from scripts.evaluate_md30_verdict import evaluate_md30_batch, export_md30_csv, export_md30_xlsx

    lib = get_3d_library()
    assert len(lib.md30_rows) == 28
    # Verify exact calibrated gamma-27 confusion metrics on balanced profile
    rep_bal = evaluate_md30_batch(ROOT / "data" / "structure_3d" / "all28_30ns_x3_master_table.csv", profile="balanced")
    cg = rep_bal["confusion_gamma_only"]
    assert cg["green"] == {"active": 6, "inactive": 2, "precision": 0.75}, cg
    assert cg["red"] == {"active": 1, "inactive": 11, "npv": 0.9167}, cg
    assert cg["balanced_acc_non_red_vs_red"] == 0.825, cg

    # Verify high_spec and high_recall profiles work cleanly
    rep_hs = evaluate_md30_batch(ROOT / "data" / "structure_3d" / "all28_30ns_x3_master_table.csv", profile="high_spec")
    rep_hr = evaluate_md30_batch(ROOT / "data" / "structure_3d" / "all28_30ns_x3_master_table.csv", profile="high_recall")
    assert rep_hs["confusion_gamma_only"]["green"]["precision"] >= 0.80, rep_hs["confusion_gamma_only"]
    assert rep_hr["confusion_gamma_only"]["non_red_sensitivity"] >= 0.91, rep_hr["confusion_gamma_only"]

    # Verify strict_sar_parent escalates CLIFF_SEVERE candidates
    rep_sar = evaluate_md30_batch(
        ROOT / "data" / "structure_3d" / "all28_30ns_x3_master_table.csv",
        profile="balanced",
        strict_sar_parent=True,
    )
    assert rep_sar["light_counts"]["red"] > rep_bal["light_counts"]["red"]

    # Verify exports (CSV + multi-sheet XLSX)
    assert b"md30_dG_plus_strain_kcal" in export_md30_csv(rep_bal)
    assert len(export_md30_xlsx(rep_bal)) > 5000

    # Verify rep*/summary.json directory aggregation & predict_cli.py --with-3d + --md30-source + --export-md30-bundle
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        for rep_i, dg_val in enumerate((-38.0, -40.0, -42.0), start=1):
            rdir = tmp / "cand_evc" / f"rep{rep_i}"
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / "summary.json").write_text(
                json.dumps({
                    "cliff_tag": "cand_evc",
                    "sample_id": "γ-EVC",
                    "residues": "EVC",
                    "anc_cb_cos": 0.99,
                    "anc_strain_kcal": 6.0,
                    "bb_rmsd_mean_A": 1.72,
                    "pocket_rmsd_mean_A": 1.22,
                    "pocket_rmsd_block_sem_A": 0.02,
                    "lobe_open_mean_dA": 0.18,
                    "nt_rmsd_mean_A": 0.85,
                    "dual_anchor_occ": 0.99,
                    "dG_MMGBSA_mean_kcal": dg_val,
                    "dG_MMGBSA_block_sem_kcal": 0.9,
                    "dG_plus_strain_kcal": dg_val + 6.0,
                    "convergence_half_drift_dG_kcal": 1.8,
                    "convergence_half_drift_pkt_A": 0.05,
                }),
                encoding="utf-8",
            )
        recs = load_md30_records(tmp)
        assert len(recs) == 1 and recs[0]["n_reps"] == 3 and recs[0]["md30_dG_plus_strain_mean_kcal"] == -34.0, recs

        # End-to-end predict_cli.py with --with-3d --md30-source --export-md30-bundle
        out_json = tmp / "cli_out.json"
        bundle_dir = tmp / "bundle_evc"
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "predict_cli.py"),
                "--seq", "γ-EVC",
                "--with-3d",
                "--md30-source", str(tmp),
                "--export-md30-bundle", str(bundle_dir),
                "--n-confs", "32",
                "--output", str(out_json),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"predict_cli failed: {proc.stderr}"
        cli_res = json.loads(out_json.read_text(encoding="utf-8"))
        v3 = cli_res["structure_3d"]["verdict"]
        assert v3["decision_layer"] == "L3_MD30" and v3["final_light"] == "green" and v3["qc_pass"] is True, v3
        assert (bundle_dir / "manifest.json").is_file() and (bundle_dir / "run_colab_long_md.py").is_file()

    print(
        f"[PASS] 3-Tier & 30nsx3 MD engine + CLI/script verified "
        f"(gamma-27 Balanced BAcc={cg['balanced_acc_non_red_vs_red']:.3f}, rep-dir aggregation & bundle export OK)"
    )


if __name__ == "__main__":
    test_peptide_parser_parity()
    test_gamma_glu_smarts_no_gln_false_positive()
    test_position_aware_features_smiles_native()
    test_refit_numerical_parity()
    test_three_tier_md30_engine_and_scripts()
    test_live_http_server()
    print("ALL TESTS PASSED!")
