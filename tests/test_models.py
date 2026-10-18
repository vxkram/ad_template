"""Copywriter, cutout and image backends, with Ollama mocked."""
import base64
import io
import json
import sys
from pathlib import Path

import httpx
import pytest
from PIL import Image

from adgen import copywriter, scenes
from adgen.cutout import cut_out

MUG = Path(__file__).parent / "fixtures" / "mug.jpg"


def ollama(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_clean_holds_small_models_to_the_brief():
    c = copywriter.clean({"angle": "Offer", "headline": '"Twenty percent off every single mug this week."',
                          "subline": "  Save   big ", "cta": "Shop the sale now please.", "scene": "A table."})
    assert c.headline == "Twenty percent off every single mug this"
    assert c.cta == "Shop the sale"
    assert c.subline == "Save big"
    assert c.angle == "offer"


def test_write_concepts_asks_for_structured_output():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        concepts = [{"angle": "a", "headline": f"H{i}", "subline": "s", "cta": "Buy now", "scene": "a table"}
                    for i in range(4)]
        return httpx.Response(200, json={"message": {"content": json.dumps({"concepts": concepts})}})

    out = copywriter.write_concepts("Kiln", "mug", "20% off", client=ollama(handler))
    assert [c.headline for c in out] == ["H0", "H1", "H2", "H3"]
    assert seen["format"] == copywriter.SCHEMA
    assert seen["think"] is False and seen["stream"] is False
    assert "Brief: 20% off" in seen["messages"][1]["content"]


def test_write_concepts_rejects_empty_output():
    def handler(req):
        return httpx.Response(200, json={"message": {"content": json.dumps({"concepts": [
            {"angle": "", "headline": "", "subline": "", "cta": "", "scene": ""}]})}})

    with pytest.raises(ValueError):
        copywriter.write_concepts("Kiln", "mug", "", client=ollama(handler))


def test_scene_prompt_keeps_the_product_out():
    p = scenes.scene_prompt("A sunlit oak table.")
    assert p.startswith("A sunlit oak table, ")
    assert "no products" in p and "no text" in p


def test_ollama_backend_decodes_the_image():
    buf = io.BytesIO()
    Image.new("RGB", (64, 32), "red").save(buf, format="PNG")

    def handler(req):
        body = json.loads(req.content)
        assert (body["width"], body["height"], body["options"]["seed"]) == (64, 32, 7)
        return httpx.Response(200, json={"image": base64.b64encode(buf.getvalue()).decode()})

    img = scenes.OllamaBackend(client=ollama(handler)).generate("p", 64, 32, 7)
    assert img.size == (64, 32)


def test_ollama_backend_explains_a_build_without_image_support():
    def handler(req):
        return httpx.Response(400, json={"error": "image generation models are not currently supported"})

    with pytest.raises(RuntimeError, match="not currently supported"):
        scenes.OllamaBackend(client=ollama(handler)).generate("p", 64, 64, 1)


def test_fake_backend_is_deterministic():
    a = scenes.FakeBackend().generate("p", 32, 48, 3)
    assert a.size == (32, 48)
    assert a.tobytes() == scenes.FakeBackend().generate("p", 32, 48, 3).tobytes()


def test_transparent_png_is_used_as_is():
    img = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    img.paste((255, 0, 0, 255), (20, 30, 60, 90))
    out = cut_out(img)
    assert out.size == (40, 60)


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Vision is macOS only")
def test_vision_lifts_the_product_off_its_background():
    out = cut_out(Image.open(MUG))
    assert out is not None and out.mode == "RGBA"
    alpha = out.getchannel("A")
    # Corners of the crop are background; the middle of the mug is solid.
    assert alpha.getpixel((2, 2)) < 30
    assert alpha.getpixel((out.width // 3, out.height // 2)) > 230


def test_backend_choice():
    assert isinstance(scenes.make_backend("fake"), scenes.FakeBackend)
    assert scenes.default_backend() in ("mflux", "diffusers")
    with pytest.raises(ValueError):
        scenes.make_backend("dalle")


def test_rembg_cuts_out_the_product_where_vision_is_missing(monkeypatch):
    pytest.importorskip("rembg")
    from adgen import cutout

    monkeypatch.setattr(cutout, "_vision_mask", lambda img: None)
    out = cutout.cut_out(Image.open(MUG))
    alpha = out.getchannel("A")
    assert alpha.getpixel((2, 2)) < 30
    assert alpha.getpixel((out.width // 3, out.height // 2)) > 230


def test_diffusers_backend_runs_flux2_klein():
    # Same pipeline class as the real model, with tiny random weights (5 MB).
    pytest.importorskip("diffusers")
    b = scenes.DiffusersBackend("optimum-intel-internal-testing/tiny-random-flux.2-klein", steps=2)
    img = b.generate("a wooden table", 128, 96, 7)
    assert img.size == (128, 96) and img.mode == "RGB"
