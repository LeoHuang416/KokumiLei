"""End-to-end smoke, numerical parity, and live HTTP API tests for KokumiLei (zero extra test deps)."""
from __future__ import annotations

import csv
import json
import socket
import sys
import threading
import time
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
from core.features import PHYSCHEM_NAMES, extract_features  # noqa: E402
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
    assert ok == 90, f"Expected 90 exact stereochemical matches, got {ok}"
    print(f"[PASS] Peptide parser stereochemical parity: {ok}/90 exact")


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


def test_refit_numerical_parity():
    orig_a = joblib.load(ROOT / "models" / "casr_model.joblib")
    orig_b = joblib.load(ROOT / "models" / "sensory_pu_model.joblib")
    refit_all()
    new_a = joblib.load(ROOT / "models" / "casr_model.joblib")
    new_b = joblib.load(ROOT / "models" / "sensory_pu_model.joblib")

    x_p, x_f, _ = extract_features(orig_a["train_smiles"][:20])
    x_c = np.hstack([x_p, x_f])
    da = float(np.max(np.abs(orig_a["model"].predict_proba(x_c)[:, 1] - new_a["model"].predict_proba(x_c)[:, 1])))
    db = float(np.max(np.abs(
        np.mean([e.predict_proba(x_p)[:, 1] for e in orig_b["estimators"]], axis=0)
        - np.mean([e.predict_proba(x_p)[:, 1] for e in new_b["estimators"]], axis=0)
    )))
    assert da < 1e-6 and db < 1e-6, f"Refit drift detected: da={da}, db={db}"
    print(f"[PASS] Refit numerical parity: Track A diff={da:.8f}, Track B diff={db:.8f}")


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
        assert "<svg" in p["svg"]

        # Verify US7615244B2 curated positive (VNHT) & conditional negative (VQ)
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "VNHT", "include_svg": False})
        assert st == 200
        p_vnht = json.loads(body)["prediction"]
        assert p_vnht["tier"] == "Confirmed_Sensory_Positive", p_vnht["tier"]
        assert "US7615244B2" in p_vnht["evidence"]["dois"], p_vnht["evidence"]

        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "VQ", "include_svg": False})
        assert st == 200
        p_vq = json.loads(body)["prediction"]
        assert p_vq["tier"] == "Confirmed_Sensory_Cond_Negative", p_vq["tier"]
        assert p_vq["physchem_brief"]["gamma_glu_motif"] == 0.0

        # Verify Borderline-AD CaSR Lead tier (amber AD 0.40-0.55, len<=5, CaSR>=0.78)
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "sequence", "sequence": "SEEK", "include_svg": False})
        assert st == 200
        p_seek = json.loads(body)["prediction"]
        assert p_seek["tier"] == "Tier2_BorderlineAD_CaSR_Lead", p_seek
        assert p_seek["track_a"]["ad_light"] == "amber"

        # Verify glycopeptide SMILES prediction (Glycopeptide I from US7615244B2 -> OOD red on Track A)
        glyco = "CC(C)[C@H](NC(=O)CC[C@H](NC1O[C@H](CO)[C@@H](O)[C@H](O)[C@H]1O)C(=O)O)C(=O)NCC(=O)O"
        st, body = _http_post_json(f"{base}/api/predict", {"mode": "smiles", "smiles": glyco, "label": "N-Glc-gEVG"})
        assert st == 200 and "<svg" in json.loads(body)["prediction"]["svg"]

        sample_bytes = (ROOT / "data" / "sample_batch.csv").read_bytes()
        st, body = _http_post_multipart(f"{base}/api/batch", "file", "sample_batch.csv", sample_bytes)
        assert st == 200
        b = json.loads(body)
        assert b["n_success"] == 10 and b["n_errors"] == 0, b
        assert b["tier_counts"].get("Tier1_DualTrack_HighPriority", 0) >= 1
        assert b["tier_counts"].get("Tier2_BorderlineAD_CaSR_Lead", 0) >= 1

        st, xbytes = _http_post_json(f"{base}/api/export", {"format": "xlsx", "results": b["results"]})
        assert st == 200 and len(xbytes) > 4000
        st, cbytes = _http_post_json(f"{base}/api/export", {"format": "csv", "results": b["results"]})
        assert st == 200 and b"Tier1_DualTrack_HighPriority" in cbytes and b"Tier2_BorderlineAD_CaSR_Lead" in cbytes

        print(f"[PASS] Live HTTP server + batch screening ({b['n_success']}/10 rows, tiers={b['tier_counts']})")
    finally:
        server.should_exit = True
        thread.join(timeout=5)


if __name__ == "__main__":
    test_peptide_parser_parity()
    test_gamma_glu_smarts_no_gln_false_positive()
    test_refit_numerical_parity()
    test_live_http_server()
    print("ALL TESTS PASSED!")
