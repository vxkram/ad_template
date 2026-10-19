# Ad Template Generator

[![tests](https://github.com/vxkram/ad_template/actions/workflows/tests.yml/badge.svg)](https://github.com/vxkram/ad_template/actions/workflows/tests.yml)

Turn one product photo and a one-line brief into a set of ready-to-post ads, in six sizes, with every model running locally on your own computer.

![The studio: brand kit, new ad set, four concepts and the editor](docs/screenshots/studio.jpg)

You give it a photo of the product (any background) and a brief like *"Autumn launch, cosy and warm, 20% off this week"*. It writes four ad concepts, paints a backdrop for each, and lays out finished ads with your brand colour and logo. Pick one, adjust the words, and download a ZIP with every size.

## How it works

Image models are good at atmosphere and bad at two things an ad can't get wrong: the product and the words. They warp a logo on a mug and garble text. So each part of the job goes to the tool that can do it reliably:

| Step | Done by | Why |
|---|---|---|
| Cut the product out of its photo | Apple Vision on macOS, [rembg](https://github.com/danielgatis/rembg) (IS-Net) on Windows and Linux | The product keeps its real pixels. Nothing generative touches it. |
| Write four concepts: headline, subline, button, scene | `qwen3.5:4b` through **Ollama**, with a JSON schema | Structured output; the prompt forbids invented claims (ratings, reviews, "best") unless they're in the brief. |
| Paint the backdrop for each concept | **FLUX.2 [klein] 4B** (Apache 2.0): [mflux](https://github.com/mflux-community/mflux) on Apple Silicon, [diffusers](https://github.com/huggingface/diffusers) on an NVIDIA GPU | It only paints an empty scene, with room left for the product and the headline. |
| Compose the ad | Plain Python and Pillow (`adgen/layout.py`) | Text set in real fonts and sized to fit; product placed with a contact shadow; brand colour on the button. |

Two layout details:

- **Readable text on any background.** The layout picks light or dark text for the scene, then measures the contrast against the least favourable pixels behind it. Only when that's under WCAG's 4.5:1 does it add a gradient behind the text, and only as strong as needed.
- **Platform-safe areas.** Story ads keep the logo, copy and product out of the top 14% and bottom 20%, which Instagram and TikTok cover with their own UI.

Each concept's scene is painted once per shape (square, tall, wide) with the same seed, then cropped to the six formats:

| Format | Size |
|---|---|
| Instagram / Facebook feed | 1080×1080 |
| Instagram portrait | 1080×1350 |
| Instagram / TikTok story | 1080×1920 |
| Facebook / LinkedIn link | 1200×628 |
| Display medium rectangle | 300×250 |
| Display leaderboard | 728×90 |

![One concept exported to the other five sizes](docs/screenshots/export.jpg)

## Requirements

- Python 3.12 and [Ollama](https://ollama.com)
- For the image model, either:
  - **macOS:** a Mac with Apple Silicon. Tested on an M4 Pro with 24 GB: about 30 seconds per scene, so a new ad set (copy plus four scenes) takes 3 to 4 minutes, and exporting every size about 1.5 minutes more.
  - **Windows or Linux:** an NVIDIA GPU. With 16 GB of video memory or more the model stays on the GPU; with less, diffusers keeps the idle parts in system RAM, which is slower. This path is covered by the test suite on Windows and Linux (with a tiny copy of the model), but it hasn't been timed on a real GPU.

The interface, layout, copywriting and cutout work on any of the three without a GPU. Without one, use the placeholder backdrops (below).

## Setup

**macOS (Apple Silicon)**

```sh
git clone https://github.com/vxkram/ad_template.git
cd ad_template
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

ollama pull qwen3.5:4b
.venv/bin/python -m adgen          # http://127.0.0.1:8010
```

The first ad set downloads [`mflux-community/flux2-klein-4b-mflux-q8`](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q8) (about 9 GB) into the Hugging Face cache.

**Windows (PowerShell)**

```powershell
git clone https://github.com/vxkram/ad_template.git
cd ad_template
py -3.12 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install -r requirements.txt

ollama pull qwen3.5:4b
.venv\Scripts\python -m adgen     # http://127.0.0.1:8010
```

Install the CUDA build of torch first, as above; the default one from PyPI is CPU-only. Linux is the same with `.venv/bin/` paths. The first ad set downloads [`black-forest-labs/FLUX.2-klein-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (about 24 GB) and rembg's cutout model (about 180 MB).

**Without a GPU**, try the interface with flat gradient backdrops instead:

```sh
ADGEN_IMAGE_BACKEND=fake .venv/bin/python -m adgen
```

(On Windows: `$env:ADGEN_IMAGE_BACKEND="fake"` before starting it.)

### Settings

| Variable | Default | |
|---|---|---|
| `ADGEN_COPY_MODEL` | `qwen3.5:4b` | Any Ollama chat model that supports structured output |
| `ADGEN_IMAGE_BACKEND` | `auto` | `auto` (mflux on Apple Silicon, diffusers elsewhere), `mflux`, `diffusers`, `ollama` or `fake` |
| `ADGEN_IMAGE_STEPS` | `4` | Denoising steps for FLUX.2 [klein] |
| `ADGEN_OLLAMA_URL` | `http://localhost:11434` | |
| `ADGEN_DATA_DIR` | `./data` | Brand kit and ad sets, as plain files |

**Why not Ollama for the images too?** Ollama shipped experimental image generation (FLUX.2 [klein], Z-Image Turbo) in January 2026, then [removed it in v0.32.6](https://github.com/ollama/ollama/releases/tag/v0.32.6) while the engine is reworked. The `ollama` backend is kept for Ollama 0.32.5 and earlier, or for when it returns.

## Tests

```sh
.venv/bin/python -m pytest
```

55 tests cover the contrast maths, copy fitting for every format and headline style, the scrim on unreadable backgrounds, the copy clean-up, both Ollama clients (mocked), both cutouts on a real photo, the diffusers pipeline with a tiny random-weight FLUX.2 [klein], and the whole API flow from upload to ZIP with placeholder scenes and canned copy. GitHub Actions runs them on Windows, Linux and macOS, then starts the app and loads the page.

## Project layout

```
adgen/
  app.py         HTTP API and static UI
  pipeline.py    background worker: cutout, copy, scenes, export
  copywriter.py  concepts from Ollama
  scenes.py      image backends: mflux, diffusers, ollama, fake
  cutout.py      product cutout: Apple Vision or rembg
  layout.py      formats, text fitting, contrast, compositing
  store.py       brand kit and ad sets on disk
  static/        the web UI (no build step)
  fonts/         Inter, Archivo Black, DM Serif Display (SIL OFL)
tests/
```

## Licence

MIT. Bundled fonts are under the SIL Open Font License (licence files next to them).
