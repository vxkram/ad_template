"""Brand kit and campaigns, kept as plain files under DATA_DIR.

data/brand.json, data/brand_logo.png
data/campaigns/<id>/campaign.json, product.png, cutout.png, scenes/*.png
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

from PIL import Image

from . import config
from .layout import STYLES

_lock = threading.Lock()

DEFAULT_BRAND = {"name": "Your Brand", "primary": "#FF5A36", "style": "modern", "has_logo": False}


def _dir() -> Path:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return config.DATA_DIR


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


# ── brand ──

def get_brand() -> dict:
    p = _dir() / "brand.json"
    return {**DEFAULT_BRAND, **json.loads(p.read_text())} if p.exists() else dict(DEFAULT_BRAND)


def save_brand(name: str, primary: str, style: str) -> dict:
    if style not in STYLES:
        raise ValueError(f"style must be one of {sorted(STYLES)}")
    if not (len(primary) == 7 and primary.startswith("#")):
        raise ValueError("primary must be a #RRGGBB colour")
    brand = {**get_brand(), "name": name.strip() or DEFAULT_BRAND["name"], "primary": primary, "style": style}
    _write_json(_dir() / "brand.json", brand)
    return brand


def logo_path() -> Path:
    return _dir() / "brand_logo.png"


def save_logo(img: Image.Image | None) -> dict:
    brand = get_brand()
    if img is None:
        logo_path().unlink(missing_ok=True)
        brand["has_logo"] = False
    else:
        img.convert("RGBA").save(logo_path())
        brand["has_logo"] = True
    _write_json(_dir() / "brand.json", brand)
    return brand


def load_logo() -> Image.Image | None:
    p = logo_path()
    return Image.open(p).convert("RGBA") if p.exists() and get_brand().get("has_logo") else None


# ── campaigns ──

def campaign_dir(cid: str) -> Path:
    if not cid.isalnum():
        raise KeyError(cid)
    return _dir() / "campaigns" / cid


def new_campaign(product: str, brief: str) -> dict:
    cid = secrets.token_hex(5)
    d = campaign_dir(cid)
    (d / "scenes").mkdir(parents=True)
    c = {"id": cid, "created": time.time(), "product": product, "brief": brief,
         "status": "queued", "message": "", "is_cutout": False, "concepts": []}
    save_campaign(c)
    return c


def get_campaign(cid: str) -> dict:
    p = campaign_dir(cid) / "campaign.json"
    if not p.exists():
        raise KeyError(cid)
    return json.loads(p.read_text())


def save_campaign(c: dict) -> None:
    with _lock:
        _write_json(campaign_dir(c["id"]) / "campaign.json", c)


def update_campaign(cid: str, fn) -> dict:
    """Read-modify-write under the lock, so the worker and API don't race."""
    with _lock:
        p = campaign_dir(cid) / "campaign.json"
        c = json.loads(p.read_text())
        fn(c)
        _write_json(p, c)
        return c


def list_campaigns() -> list[dict]:
    root = _dir() / "campaigns"
    if not root.exists():
        return []
    out = []
    for p in root.glob("*/campaign.json"):
        c = json.loads(p.read_text())
        out.append({k: c[k] for k in ("id", "created", "product", "status")})
    return sorted(out, key=lambda c: c["created"], reverse=True)


def scene_path(cid: str, index: int, shape: str, seed: int) -> Path:
    return campaign_dir(cid) / "scenes" / f"{index}-{shape}-{seed}.png"
