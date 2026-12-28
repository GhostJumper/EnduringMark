"""Local web page. Bound to 127.0.0.1 and protected against requests from other websites."""

from __future__ import annotations

import json
import secrets
import threading
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import robustness
from .cli import output_name
from .engines import Engines
from .imaging import encode_image, flatten, load_image
from .payload import format_id, parse_id
from .pipeline import Settings, Watermarker
from .store import PROJECT_ROOT, Store
from .visible import VisibleSettings, apply_visible

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 100 * 1024 * 1024
PREVIEW_SIDE = 1600


def _read_upload(file: UploadFile) -> bytes:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Files are limited to 100 MB")
    return data


def _parse_settings(text: str) -> Settings:
    try:
        return Settings.from_dict(json.loads(text))
    except (TypeError, ValueError, AttributeError) as error:
        raise HTTPException(422, f"Invalid settings: {error}") from error


def create_app(store: Store | None = None, engines: Engines | None = None, output: Path | None = None) -> FastAPI:
    marker = Watermarker(store or Store(), engines or Engines())
    output = output or PROJECT_ROOT / "output"
    previews: OrderedDict[str, np.ndarray] = OrderedDict()
    preview_lock = threading.Lock()

    app = FastAPI(title="EnduringMark", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Other websites cannot send this header without a CORS permission, which is never granted.
        if request.method in {"POST", "DELETE"} and request.headers.get("x-watermark") != "1":
            return JSONResponse({"detail": "Request blocked"}, 403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        return response

    @app.exception_handler(ValueError)
    async def invalid_input(_: Request, error: ValueError):
        return JSONResponse({"detail": str(error)}, 422)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/app.js")
    def script():
        return FileResponse(STATIC / "app.js", media_type="text/javascript")

    @app.get("/api/defaults")
    def defaults():
        return asdict(Settings())

    @app.post("/api/preview-image")
    def preview_image(file: Annotated[UploadFile, File()]):
        image = flatten(load_image(_read_upload(file)))
        small = Image.fromarray(image.rgb)
        small.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.Resampling.LANCZOS)
        token = secrets.token_urlsafe(16)
        with preview_lock:
            previews[token] = np.asarray(small)
            while len(previews) > 8:
                previews.popitem(last=False)
        return {"token": token, "width": image.size[0], "height": image.size[1]}

    @app.post("/api/preview")
    def preview(token: Annotated[str, Form()], settings: Annotated[str, Form()]):
        with preview_lock:
            image = previews.get(token)
        if image is None:
            raise HTTPException(404, "Preview expired. Please select the image again.")
        visible: VisibleSettings = _parse_settings(settings).visible
        return Response(encode_image(apply_visible(image, visible), "jpeg", 92), media_type="image/jpeg")

    @app.post("/api/protect")
    def protect(file: Annotated[UploadFile, File()], settings: Annotated[str, Form()],
                recipient: Annotated[str, Form()] = "", note: Annotated[str, Form()] = ""):
        parsed, name = _parse_settings(settings), Path(file.filename or "image").name
        result = marker.protect(_read_upload(file), parsed, name=name, recipient=recipient[:200], note=note[:1000])
        output.mkdir(parents=True, exist_ok=True)
        target = output / output_name(Path(name).stem, recipient, result.image_id, result.format)
        target.write_bytes(result.data)
        return {"id": format_id(result.image_id), "file": target.name, "folder": str(output.resolve()),
                "psnr": round(result.psnr, 1), "warnings": result.warnings}

    @app.get("/api/output/{name}")
    def download(name: str):
        target = output / Path(name).name
        if not target.is_file():
            raise HTTPException(404, "File not found")
        return FileResponse(target, filename=target.name)

    @app.post("/api/verify")
    def verify(file: Annotated[UploadFile, File()]):
        return marker.verify(_read_upload(file)).to_dict()

    @app.post("/api/test")
    def test(file: Annotated[UploadFile, File()], settings: Annotated[str, Form()]):
        outcomes = list(robustness.run([("image", _read_upload(file))], _parse_settings(settings), marker.engines))
        return robustness.summarize(outcomes)

    @app.get("/api/records")
    def records():
        return [asdict(r) | {"image_id": format_id(r.image_id)} for r in marker.store.list(200)]

    @app.delete("/api/records/{image_id}", status_code=204)
    def delete_record(image_id: str):
        if not marker.store.remove(parse_id(image_id)):
            raise HTTPException(404, "Unknown ID")

    @app.get("/api/reference/{image_id}")
    def reference(image_id: str):
        data = marker.store.reference(parse_id(image_id))
        if data is None:
            raise HTTPException(404, "Unknown ID")
        return Response(data, media_type="image/webp")

    return app
