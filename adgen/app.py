"""HTTP API and the single-page UI."""
from __future__ import annotations

import io
import random
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from . import config, pipeline, store
from .layout import FORMATS, STYLES
from .scenes import make_backend

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 15 * 1024 * 1024
# Pillow can read dozens of formats. Uploads only get the three people use, so
# a crafted file can't reach the decoders for the rest.
UPLOAD_FORMATS = ("PNG", "JPEG", "WEBP")


class BrandIn(BaseModel):
    name: str = Field(max_length=40)
    primary: str
    style: str


class ConceptEdit(BaseModel):
    headline: str = Field(max_length=80)
    subline: str = Field("", max_length=160)
    cta: str = Field(max_length=24)


def create_app(backend=None, copy_fn=None) -> FastAPI:
    app = FastAPI(title="Ad Template Generator")
    worker = pipeline.Worker(backend or make_backend(),
                             **({"copy_fn": copy_fn} if copy_fn else {}))
    app.state.worker = worker

    def campaign(cid: str) -> dict:
        try:
            return store.get_campaign(cid)
        except KeyError:
            raise HTTPException(404, "No such campaign")

    def concept_index(c: dict, index: int) -> int:
        if not 0 <= index < len(c["concepts"]):
            raise HTTPException(404, "No such concept")
        return index

    async def read_image(upload: UploadFile) -> Image.Image:
        data = await upload.read()
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Image is larger than 15 MB")
        try:
            img = Image.open(io.BytesIO(data), formats=UPLOAD_FORMATS)
            img.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "Upload a PNG, JPEG or WebP image")
        return img

    # ── setup ──

    @app.get("/api/meta")
    def meta():
        return {
            "formats": [{"key": f.key, "label": f.label, "size": f.size} for f in FORMATS.values()],
            "styles": list(STYLES),
            "image_backend": worker.backend.name,
            "copy_model": config.COPY_MODEL,
        }

    # ── brand kit ──

    @app.get("/api/brand")
    def get_brand():
        return store.get_brand()

    @app.put("/api/brand")
    def put_brand(b: BrandIn):
        try:
            return store.save_brand(b.name, b.primary, b.style)
        except ValueError as e:
            raise HTTPException(422, str(e))

    @app.put("/api/brand/logo")
    async def put_logo(file: UploadFile = File(...)):
        return store.save_logo(await read_image(file))

    @app.delete("/api/brand/logo")
    def delete_logo():
        return store.save_logo(None)

    @app.get("/api/brand/logo.png")
    def get_logo():
        if not store.get_brand().get("has_logo"):
            raise HTTPException(404)
        return FileResponse(store.logo_path(), headers={"Cache-Control": "no-store"})

    # ── campaigns ──

    @app.get("/api/campaigns")
    def list_campaigns():
        return store.list_campaigns()

    @app.post("/api/campaigns", status_code=201)
    async def create_campaign(photo: UploadFile = File(...), product: str = Form(..., max_length=120),
                              brief: str = Form("", max_length=400)):
        img = await read_image(photo)
        if not product.strip():
            raise HTTPException(422, "Say what the product is")
        c = store.new_campaign(product.strip(), brief.strip())
        img.thumbnail((2048, 2048))
        img.save(store.campaign_dir(c["id"]) / "product.png")
        worker.submit(pipeline.job_create, c["id"])
        return c

    @app.get("/api/campaigns/{cid}")
    def get_campaign(cid: str):
        return campaign(cid)

    @app.patch("/api/campaigns/{cid}/concepts/{index}")
    def edit_concept(cid: str, index: int, edit: ConceptEdit):
        i = concept_index(campaign(cid), index)
        # Edited copy invalidates any exported ZIP.
        return store.update_campaign(cid, lambda c: c["concepts"][i].update(
            headline=edit.headline.strip(), subline=edit.subline.strip(),
            cta=edit.cta.strip(), export="none"))

    @app.post("/api/campaigns/{cid}/concepts/{index}/reroll")
    def reroll(cid: str, index: int):
        c = campaign(cid)
        i = concept_index(c, index)
        if c["status"] == "working":
            raise HTTPException(409, "Still working on this campaign")
        c = store.update_campaign(cid, lambda c: c["concepts"][i].update(
            seed=random.randrange(2**31), preview=False, export="none"))
        worker.submit(pipeline.job_reroll, cid, i)
        return c

    @app.post("/api/campaigns/{cid}/concepts/{index}/export")
    def export(cid: str, index: int):
        c = campaign(cid)
        i = concept_index(c, index)
        if not c["concepts"][i]["preview"]:
            raise HTTPException(409, "The scene isn't painted yet")
        c = store.update_campaign(cid, lambda c: c["concepts"][i].update(export="queued"))
        worker.submit(pipeline.job_export, cid, i)
        return c

    @app.get("/api/campaigns/{cid}/concepts/{index}/ads.zip")
    def download(cid: str, index: int):
        c = campaign(cid)
        i = concept_index(c, index)
        path = store.campaign_dir(cid) / f"concept-{i + 1}.zip"
        if c["concepts"][i]["export"] != "ready" or not path.exists():
            raise HTTPException(409, "Export isn't ready")
        slug = "".join(ch if ch.isalnum() else "-" for ch in c["product"].lower())[:30].strip("-")
        return FileResponse(path, filename=f"{slug or 'ads'}-concept-{i + 1}.zip")

    @app.get("/api/campaigns/{cid}/concepts/{index}/{fmt}.png")
    def render(cid: str, index: int, fmt: str):
        c = campaign(cid)
        i = concept_index(c, index)
        if fmt not in FORMATS:
            raise HTTPException(404, "No such format")
        if not c["concepts"][i]["preview"]:
            raise HTTPException(409, "The scene isn't painted yet")
        return Response(pipeline.render_png(cid, i, fmt), media_type="image/png",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/campaigns/{cid}/product.png")
    def product(cid: str):
        campaign(cid)
        img, _ = pipeline.product_img(cid)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app
