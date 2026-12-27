import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .gallery import DEMO_PATH, Gallery
from .showcase import BASELINE, PORTFOLIO, WEB
from .vision import MAX_BYTES, PhotoError, Vision

METRICS = {
    "retrieval": ("recall_at_1", "recall_at_3", "mrr", "coverage", "recall_at_1_ci95",
                  "recall_at_1_delta_vs_hog", "recall_at_1_delta_vs_hog_ci95", "people", "queries", "gallery_photos"),
    "reconstruction": ("mae", "psnr_db", "photos", "epoch"),
    "generation": ("hog_mmd_squared", "mean_nearest_train_hog_cosine", "sample_count", "train_comparison_photos", "epoch"),
}
GRIDS = {"reconstruction": "reconstructions", "generation": "samples"}
REPORT_FIELDS = ("version", "split", "dataset", "dataset_kind", "preprocessing", "dataset_people",
                 "skipped_photos", "config", "hardware")


def open_benchmark(path: Path | None) -> tuple[dict | None, dict[tuple[str, str], Path]]:
    source = path or WEB / "verification.json"
    if not source.is_file() and path is None:
        return None, {}
    raw = json.loads(source.read_text())
    if raw.get("version") != 1 or raw.get("split") not in {"dev", "test"}:
        raise ValueError("The studio requires a CelebMatch evaluation report.")
    report = {field: raw[field] for field in REPORT_FIELDS}
    report["task_checkpoints"] = raw.get("task_checkpoints", False)
    report["models"] = []
    grids = {}
    for model in raw["models"]:
        name = model["model"]
        if name not in {"hog", "metric", "ae", "vae", "aae", "dcgan", "wgan-gp"}:
            raise ValueError(f"Unknown model in the benchmark report: {name}")
        row = {"model": name, "epoch": model["epoch"]}
        for kind, keys in METRICS.items():
            if kind not in model:
                continue
            metrics = model[kind]
            row[kind] = {key: metrics[key] for key in keys if key in metrics}
            if path is not None and kind in GRIDS:
                suffix = "-dev" if report["split"] == "dev" else ""
                filename = f"{GRIDS[kind]}{suffix}.png"
                grid = source.parent / name / filename
                if metrics.get("grid") == filename and grid.is_file():
                    grids[name, kind] = grid
                    row[kind]["image"] = f"/api/benchmark/{name}/{kind}"
        report["models"].append(row)
    return report, grids


def create_app(index_path: Path | None = None, report_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        vision = Vision.from_environment()
        app.state.vision = vision
        app.state.gallery = Gallery.from_index(index_path, vision) if index_path else Gallery.example(vision)
        app.state.report, app.state.grids = open_benchmark(report_path)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def portfolio():
        return FileResponse(PORTFOLIO)

    @app.get("/match")
    def photo_lab():
        return FileResponse(WEB / "studio.html")

    @app.get("/lessons/")
    @app.get("/lessons/index.html")
    def lessons():
        return FileResponse(WEB / "index.html")

    app.mount("/lessons/static", StaticFiles(directory=WEB), name="lesson_assets")

    @app.get("/figures/baseline.svg")
    @app.get("/lessons/figures/baseline.svg")
    def training_chart():
        return FileResponse(BASELINE, media_type="image/svg+xml")

    @app.get("/api/health")
    def health(request: Request):
        gallery = request.app.state.gallery
        return {"ready": True, "people": gallery.people, "demo": gallery.demo}

    @app.get("/api/studio")
    def studio_status(request: Request):
        gallery = request.app.state.gallery
        encoder = request.app.state.vision.encoder
        label = getattr(encoder, "label", "HOG" if encoder.signature.startswith("lbp-") else "SFace")
        return {"people": gallery.people, "photos": len(gallery.references), "demo": gallery.demo, "model": label}

    @app.get("/api/benchmark")
    def benchmark(request: Request):
        return {"report": request.app.state.report}

    @app.get("/api/benchmark/{model}/{kind}")
    def benchmark_sample(model: str, kind: str, request: Request):
        image = request.app.state.grids.get((model, kind))
        if image is None:
            raise HTTPException(404)
        return FileResponse(image, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/demo/{portrait}")
    @app.get("/lessons/demo/{portrait}")
    def demo_portrait(portrait: str):
        portrait = portrait.removesuffix(".jpg")
        if portrait not in {"collins", "hopper"}:
            raise HTTPException(404)
        return FileResponse(DEMO_PATH / f"{portrait}.jpg", media_type="image/jpeg")

    @app.get("/api/portraits/{photo_id}")
    def portrait(photo_id: int, request: Request):
        references = request.app.state.gallery.references
        if not 0 <= photo_id < len(references):
            raise HTTPException(404)
        return Response(references[photo_id].portrait, media_type="image/jpeg",
                        headers={"Cache-Control": "no-cache"})

    @app.post("/api/match")
    async def match(request: Request):
        if request.headers.get("content-type") != "application/octet-stream":
            raise HTTPException(415, "Send a JPEG, PNG, or WebP photo.")
        content = bytearray()
        async for chunk in request.stream():
            if len(content) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Choose a photo under 8 MB.")
            content.extend(chunk)

        try:
            vector, _ = await run_in_threadpool(request.app.state.vision.describe, bytes(content))
        except PhotoError as exc:
            raise HTTPException(422, str(exc)) from exc
        gallery = request.app.state.gallery
        matches = await run_in_threadpool(gallery.match, vector)
        return JSONResponse({"matches": matches}, headers={"Cache-Control": "no-store"})

    return app


configured_index = os.environ.get("CELEBMATCH_INDEX")
configured_report = os.environ.get("CELEBMATCH_REPORT")
app = create_app(Path(configured_index) if configured_index else None,
                 Path(configured_report) if configured_report else None)
