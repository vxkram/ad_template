"""Settings, all overridable with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OLLAMA_URL = os.environ.get("ADGEN_OLLAMA_URL", "http://localhost:11434")
COPY_MODEL = os.environ.get("ADGEN_COPY_MODEL", "qwen3.5:4b")

# auto (mflux on Apple Silicon, diffusers elsewhere), mflux, diffusers,
# ollama (for Ollama builds that still ship image generation, 0.32.5 and
# earlier), or fake (flat gradients; for tests and for trying the UI without
# downloading a model).
IMAGE_BACKEND = os.environ.get("ADGEN_IMAGE_BACKEND", "auto")
MFLUX_MODEL = os.environ.get("ADGEN_MFLUX_MODEL", "mflux-community/flux2-klein-4b-mflux-q8")
DIFFUSERS_MODEL = os.environ.get("ADGEN_DIFFUSERS_MODEL", "black-forest-labs/FLUX.2-klein-4B")
OLLAMA_IMAGE_MODEL = os.environ.get("ADGEN_OLLAMA_IMAGE_MODEL", "x/flux2-klein:4b-fp8")
IMAGE_STEPS = int(os.environ.get("ADGEN_IMAGE_STEPS", "4"))

DATA_DIR = Path(os.environ.get("ADGEN_DATA_DIR", ROOT / "data"))
