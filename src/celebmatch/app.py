import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .gallery import DEMO_PATH, Gallery
from .showcase import BASELINE, WEB
from .vision import MAX_BYTES, PhotoError, Vision


def create_app(index_path: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        vision = Vision.from_environment()
        app.state.vision = vision
        app.state.gallery = Gallery.from_index(index_path, vision) if index_path else Gallery.example(vision)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/match")
    def photo_lab():
        return FileResponse(WEB / "match.html")

    @app.get("/figures/baseline.svg")
    def training_chart():
        return FileResponse(BASELINE, media_type="image/svg+xml")

    @app.get("/api/health")
    def health(request: Request):
        gallery = request.app.state.gallery
        return {"ready": True, "people": gallery.people, "demo": gallery.demo}

    @app.get("/demo/{portrait}")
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
app = create_app(Path(configured_index) if configured_index else None)
