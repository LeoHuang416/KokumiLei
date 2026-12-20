"""KokumiLei FastAPI Web Server & One-Command Local Launcher.

Run locally:
    python app.py
Run in production / Docker / Hugging Face Spaces:
    uvicorn app:app --host 0.0.0.0 --port 7860
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.predictor import get_predictor
from routers import conjugate, dual_track, structure3d

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up models and reference fingerprints at startup
    get_predictor()
    yield


app = FastAPI(
    title="KokumiLei",
    description="Dual-Track Kokumi Peptide Prediction Server (Track A hCaSR + Track B Human Sensory PU + 3-Tier 3D/30ns MD Filter)",
    version="1.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _no_cache_frontend_assets(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


app.include_router(dual_track.router)
app.include_router(structure3d.router)
app.include_router(conjugate.router)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index():
    return FileResponse(WEB_DIR / "index.html")


def _is_port_in_use(host: str, port: int) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "", "localhost") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((check_host, port)) == 0


def main():
    parser = argparse.ArgumentParser(description="Launch KokumiLei Dual-Track Web Server.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    args = parser.parse_args()

    if _is_port_in_use(args.host, args.port):
        print(
            f"[ERROR] Port {args.port} on {args.host} is already in use by another process!\n"
            f"        请先关闭占用 {args.port} 端口的旧 app.py 进程，或改用 --port {args.port + 1} 启动，避免浏览器打开旧版缓存服务。",
            file=sys.stderr,
        )
        sys.exit(1)

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser and args.host in ("127.0.0.1", "localhost"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    print(f"KokumiLei Server starting at {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
