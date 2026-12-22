"""The whole flow through the HTTP API, with placeholder scenes and canned copy."""
import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from adgen import config
from adgen.app import create_app
from adgen.copywriter import Concept
from adgen.layout import FORMATS
from adgen.scenes import FakeBackend

MUG = Path(__file__).parent / "fixtures" / "mug.jpg"


def canned_copy(brand, product, brief):
    return [Concept(f"angle {i}", f"Headline {i}", "A subline", "Shop now", "an oak table") for i in range(4)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    app = create_app(backend=FakeBackend(), copy_fn=canned_copy)
    with TestClient(app) as c:
        c.worker = app.state.worker
        yield c


def png(**kw):
    buf = io.BytesIO()
    Image.new("RGB", (200, 150), kw.get("color", "white")).save(buf, format="PNG")
    return buf.getvalue()


def make_campaign(client):
    r = client.post("/api/campaigns", data={"product": "Red mug", "brief": "20% off"},
                    files={"photo": ("mug.jpg", MUG.read_bytes(), "image/jpeg")})
    assert r.status_code == 201
    client.worker.join()
    return r.json()["id"]


def test_brand_kit_round_trip(client):
    assert client.get("/api/brand").json()["has_logo"] is False
    r = client.put("/api/brand", json={"name": "Kiln & Co", "primary": "#1F6F5C", "style": "bold"})
    assert r.status_code == 200
    assert client.get("/api/brand").json()["name"] == "Kiln & Co"
    assert client.put("/api/brand", json={"name": "x", "primary": "teal", "style": "bold"}).status_code == 422
    assert client.put("/api/brand", json={"name": "x", "primary": "#000000", "style": "comic"}).status_code == 422

    assert client.put("/api/brand/logo", files={"file": ("l.png", png(), "image/png")}).json()["has_logo"]
    assert client.get("/api/brand/logo.png").status_code == 200
    assert client.delete("/api/brand/logo").json()["has_logo"] is False
    assert client.get("/api/brand/logo.png").status_code == 404


def test_new_campaign_writes_concepts_and_paints_previews(client):
    cid = make_campaign(client)
    c = client.get(f"/api/campaigns/{cid}").json()
    assert c["status"] == "ready"
    assert len(c["concepts"]) == 4
    assert all(k["preview"] for k in c["concepts"])
    assert client.get("/api/campaigns").json()[0]["id"] == cid


@pytest.mark.parametrize("key", FORMATS)
def test_each_format_renders(client, key):
    cid = make_campaign(client)
    r = client.get(f"/api/campaigns/{cid}/concepts/1/{key}.png")
    assert r.status_code == 200
    assert Image.open(io.BytesIO(r.content)).size == FORMATS[key].size


def test_editing_copy_changes_the_ad(client):
    cid = make_campaign(client)
    before = client.get(f"/api/campaigns/{cid}/concepts/0/square.png").content
    r = client.patch(f"/api/campaigns/{cid}/concepts/0", json={"headline": "Brand new words", "subline": "", "cta": "Go"})
    assert r.json()["concepts"][0]["headline"] == "Brand new words"
    assert client.get(f"/api/campaigns/{cid}/concepts/0/square.png").content != before


def test_export_zips_every_format(client):
    cid = make_campaign(client)
    assert client.get(f"/api/campaigns/{cid}/concepts/2/ads.zip").status_code == 409
    client.post(f"/api/campaigns/{cid}/concepts/2/export")
    client.worker.join()
    r = client.get(f"/api/campaigns/{cid}/concepts/2/ads.zip")
    assert r.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(r.content)).namelist()
    assert names == [f"{k}-{f.size[0]}x{f.size[1]}.png" for k, f in FORMATS.items()]

    # Editing the copy afterwards makes the ZIP stale.
    client.patch(f"/api/campaigns/{cid}/concepts/2", json={"headline": "New", "subline": "", "cta": "Go"})
    assert client.get(f"/api/campaigns/{cid}/concepts/2/ads.zip").status_code == 409


def test_reroll_changes_the_seed(client):
    cid = make_campaign(client)
    seed = client.get(f"/api/campaigns/{cid}").json()["concepts"][0]["seed"]
    client.post(f"/api/campaigns/{cid}/concepts/0/reroll")
    client.worker.join()
    k = client.get(f"/api/campaigns/{cid}").json()["concepts"][0]
    assert k["seed"] != seed and k["preview"]


def test_copy_model_failure_is_reported(client, tmp_path, monkeypatch):
    def broken(*a):
        raise ConnectionError("Ollama isn't running")

    client.worker.copy_fn = broken
    r = client.post("/api/campaigns", data={"product": "Mug"}, files={"photo": ("m.png", png(), "image/png")})
    client.worker.join()
    c = client.get(f"/api/campaigns/{r.json()['id']}").json()
    assert c["status"] == "error" and "Ollama" in c["message"]


@pytest.mark.parametrize("fmt, status", [
    ("PNG", 200), ("JPEG", 200), ("WEBP", 200), ("GIF", 400), ("TIFF", 400), ("BMP", 400)])
def test_uploads_accept_only_common_formats(client, fmt, status):
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(buf, format=fmt)
    # The name and type claim PNG, so only the content can decide.
    r = client.put("/api/brand/logo", files={"file": ("l.png", buf.getvalue(), "image/png")})
    assert r.status_code == status


def test_bad_requests(client):
    assert client.post("/api/campaigns", data={"product": "Mug"},
                       files={"photo": ("x.png", b"not an image", "image/png")}).status_code == 400
    assert client.post("/api/campaigns", data={"product": " "},
                       files={"photo": ("x.png", png(), "image/png")}).status_code == 422
    assert client.get("/api/campaigns/nope").status_code == 404
    assert client.get("/api/campaigns/../etc").status_code == 404
    cid = make_campaign(client)
    assert client.get(f"/api/campaigns/{cid}/concepts/9/square.png").status_code == 404
    assert client.get(f"/api/campaigns/{cid}/concepts/0/billboard.png").status_code == 404
