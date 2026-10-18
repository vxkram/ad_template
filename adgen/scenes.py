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


class DiffusersBackend:
    """FLUX.2 [klein] 4B through Hugging Face diffusers: NVIDIA GPUs on
    Windows and Linux (CUDA), or Apple GPUs (MPS) if mflux isn't installed."""
    name = "diffusers"

    def __init__(self, model: str = config.DIFFUSERS_MODEL, steps: int = config.IMAGE_STEPS):
        self.model_path, self.steps = model, steps
        self._pipe = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipe is not None

    def load(self):
        if self._pipe is None:
            import torch
            from diffusers import Flux2KleinPipeline

            if torch.cuda.is_available():
                pipe = Flux2KleinPipeline.from_pretrained(self.model_path, dtype=torch.bfloat16)
                # About 13 GB of weights: GPUs with less memory than that keep
                # the parts that aren't running in system RAM instead.
                if torch.cuda.get_device_properties(0).total_memory < 16 * 1024**3:
                    pipe.enable_model_cpu_offload()
                else:
                    pipe.to("cuda")
            elif torch.backends.mps.is_available():
                pipe = Flux2KleinPipeline.from_pretrained(self.model_path, dtype=torch.bfloat16).to("mps")
            else:
                pipe = Flux2KleinPipeline.from_pretrained(self.model_path, dtype=torch.float32)
            self._pipe = pipe
        return self._pipe

    def generate(self, prompt: str, width: int, height: int, seed: int) -> Image.Image:
        import torch

        with self._lock:
            pipe = self.load()
            gen = torch.Generator("cpu").manual_seed(seed)
            out = pipe(prompt=prompt, width=width, height=height, guidance_scale=1.0,
                       num_inference_steps=self.steps, generator=gen)
        return out.images[0].convert("RGB")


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


BACKENDS = {"fake": FakeBackend, "mflux": MfluxBackend, "diffusers": DiffusersBackend,
            "ollama": OllamaBackend}


def default_backend() -> str:
    """mflux on Apple Silicon (fastest there), diffusers everywhere else."""
    try:
        import mflux  # noqa: F401
        return "mflux"
    except ImportError:
        return "diffusers"


def make_backend(name: str = config.IMAGE_BACKEND):
    if name == "auto":
        name = default_backend()
    if name not in BACKENDS:
        raise ValueError(f"ADGEN_IMAGE_BACKEND must be auto or one of {sorted(BACKENDS)}")
    return BACKENDS[name]()
