"""The steps that turn a product photo and a brief into finished ads.

Generation is slow (seconds per scene) and the GPU can only do one at a time,
so it runs on a single background worker thread; the API only queues work and
reports progress.
"""
from __future__ import annotations

import io
import queue
import random
import threading
import traceback
import zipfile

from PIL import Image

from . import store
from .copywriter import write_concepts
from .cutout import cut_out
from .layout import FORMATS, SCENE_SIZES, Brand, Copy, render
from .scenes import scene_prompt

PREVIEW_SHAPE = "square"


class Worker:
    def __init__(self, backend, copy_fn=write_concepts):
        self.backend = backend
        self.copy_fn = copy_fn
        self.q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, fn, *args) -> None:
        self.q.put((fn, args))

    def join(self) -> None:
        self.q.join()

    def _run(self) -> None:
        while True:
            fn, args = self.q.get()
            try:
                fn(self, *args)
            except Exception as e:  # report on the campaign, keep the worker alive
                traceback.print_exc()
                cid = args[0]
                store.update_campaign(cid, lambda c: c.update(status="error", message=str(e)))
            finally:
                self.q.task_done()


def _scene(worker: Worker, cid: str, index: int, shape: str) -> Image.Image:
    c = store.get_campaign(cid)
    concept = c["concepts"][index]
    path = store.scene_path(cid, index, shape, concept["seed"])
    if not path.exists():
        w, h = SCENE_SIZES[shape]
        img = worker.backend.generate(scene_prompt(concept["scene"]), w, h, concept["seed"])
        img.save(path)
    return Image.open(path)


def _set(cid: str, **kw) -> None:
    store.update_campaign(cid, lambda c: c.update(**kw))


def _set_concept(cid: str, index: int, **kw) -> None:
    store.update_campaign(cid, lambda c: c["concepts"][index].update(**kw))


# ── jobs (run on the worker) ──

def job_create(worker: Worker, cid: str) -> None:
    """Cut out the product, write the concepts, then paint a preview scene for each."""
    d = store.campaign_dir(cid)
    _set(cid, status="working", message="Cutting out the product")
    product = Image.open(d / "product.png")
    cut = cut_out(product)
    if cut is not None:
        cut.save(d / "cutout.png")
    _set(cid, is_cutout=cut is not None)

    c = store.get_campaign(cid)
    brand = store.get_brand()
    _set(cid, message="Writing ad concepts")
    concepts = worker.copy_fn(brand["name"], c["product"], c["brief"])
    _set(cid, concepts=[{**k.to_dict(), "seed": random.randrange(2**31), "preview": False,
                         "export": "none"} for k in concepts])

    for i in range(len(concepts)):
        if i == 0 and not getattr(worker.backend, "loaded", True):
            _set(cid, message="Loading the image model (the very first run also downloads it, about 9 GB)")
            worker.backend.load()
        _set(cid, message=f"Painting scene {i + 1} of {len(concepts)}")
        _scene(worker, cid, i, PREVIEW_SHAPE)
        _set_concept(cid, i, preview=True)
    _set(cid, status="ready", message="")


def job_reroll(worker: Worker, cid: str, index: int) -> None:
    _set(cid, status="working", message=f"Repainting scene {index + 1}")
    _scene(worker, cid, index, PREVIEW_SHAPE)
    _set_concept(cid, index, preview=True)
    _set(cid, status="ready", message="")


def job_export(worker: Worker, cid: str, index: int) -> None:
    """Paint the tall and wide versions of the scene, then render every format."""
    for shape in ("tall", "wide"):
        _set_concept(cid, index, export=f"painting {shape} scene")
        _scene(worker, cid, index, shape)
    _set_concept(cid, index, export="packing")
    zip_path = store.campaign_dir(cid) / f"concept-{index + 1}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for key in FORMATS:
            png = render_png(cid, index, key)
            w, h = FORMATS[key].size
            z.writestr(f"{key}-{w}x{h}.png", png)
    _set_concept(cid, index, export="ready")


# ── rendering (cheap, runs inline in the API) ──

def brand_obj() -> Brand:
    b = store.get_brand()
    return Brand(name=b["name"], primary=b["primary"], style=b["style"], logo=store.load_logo())


def product_img(cid: str) -> tuple[Image.Image, bool]:
    d = store.campaign_dir(cid)
    if (d / "cutout.png").exists():
        return Image.open(d / "cutout.png"), True
    return Image.open(d / "product.png"), False


def render_png(cid: str, index: int, fmt_key: str) -> bytes:
    fmt = FORMATS[fmt_key]
    c = store.get_campaign(cid)
    concept = c["concepts"][index]
    path = store.scene_path(cid, index, fmt.scene, concept["seed"])
    if not path.exists():  # format's own shape not painted yet: crop the square
        path = store.scene_path(cid, index, PREVIEW_SHAPE, concept["seed"])
    product, is_cutout = product_img(cid)
    img = render(fmt, Image.open(path), product, is_cutout,
                 Copy(concept["headline"], concept["subline"], concept["cta"]), brand_obj())
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
