"""Background scenes from a local image model.

The image model only ever paints the backdrop; the product and the words are
added by layout.py. That keeps the product's pixels exact and the text sharp,
which diffusion models can't guarantee.
"""
from __future__ import annotations

import base64
import io
import threading

import httpx
from PIL import Image, ImageDraw

from . import config

SCENE_SUFFIX = (
    ", professional product photography backdrop, empty surface in the lower middle, "
    "clean negative space in the upper part, nothing on the surface, no products, "
    "no people, no text, no logos, soft natural shadows, shallow depth of field, "
    "high detail, 35mm photo"
)


def scene_prompt(scene: str) -> str:
    return scene.rstrip(". ") + SCENE_SUFFIX


class FakeBackend:
    """Two-colour gradient seeded from the prompt. No model needed."""
    name = "fake"
    loaded = True

    def generate(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        h = abs(hash((prompt, seed)))
        top = (60 + h % 150, 60 + (h // 7) % 150, 60 + (h // 49) % 150)
        bottom = tuple(max(0, c - 50) for c in top)
        img = Image.new("RGB", (width, height))
        d = ImageDraw.Draw(img)
        for y in range(height):
            t = y / max(height - 1, 1)
            d.line([(0, y), (width, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))
        return img


class MfluxBackend:
    """FLUX.2 [klein] 4B through mflux (MLX, Apple Silicon)."""
    name = "mflux"

    def __init__(self, model: str = config.MFLUX_MODEL, steps: int = config.IMAGE_STEPS):
        self.model_path, self.steps = model, steps
        self._model = None
        self._lock = threading.Lock()   # one generation at a time on the GPU

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self):
        if self._model is None:
            from mflux.models.common.config import ModelConfig
            from mflux.models.flux2.variants import Flux2Klein

            self._model = Flux2Klein(model_config=ModelConfig.flux2_klein_4b(),
                                     model_path=self.model_path)
        return self._model

    def generate(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        with self._lock:
            out = self.load().generate_image(
                seed=seed, prompt=prompt, num_inference_steps=self.steps,
                width=width, height=height)
        return out.image.convert("RGB")


class OllamaBackend:
    """Ollama's experimental image generation (Ollama 0.32.5 and earlier)."""
    name = "ollama"
    loaded = True

    def __init__(self, model: str = config.OLLAMA_IMAGE_MODEL, client: httpx.Client | None = None):
        self.model = model
        self.client = client or httpx.Client(timeout=600)

    def generate(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        r = self.client.post(f"{config.OLLAMA_URL}/api/generate", json={
            "model": self.model, "prompt": prompt, "stream": False,
            "width": width, "height": height, "options": {"seed": seed}})
        body = r.json()
        if r.status_code != 200 or "error" in body:
            raise RuntimeError(f"Ollama image generation failed: {body.get('error', r.status_code)}")
        b64 = body.get("image") or (body.get("images") or [None])[0]
        if not b64:
            raise RuntimeError("Ollama returned no image")
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def make_backend(name: str = config.IMAGE_BACKEND):
    return {"fake": FakeBackend, "mflux": MfluxBackend, "ollama": OllamaBackend}[name]()
