# Ad Template Generator

Turn one product photo and a one-line brief into a set of ready-to-post ads, in six sizes, entirely on your Mac.

![The studio: brand kit, new ad set, four concepts and the editor](docs/screenshots/studio.jpg)

You give it a photo of the product (any background) and a brief like *"Autumn launch, cosy and warm, 20% off this week"*. It writes four ad concepts, paints a backdrop for each, and lays out finished ads with your brand colour and logo. Pick one, adjust the words, and download a ZIP with every size.

## How it works

Image models are good at atmosphere and bad at two things an ad can't get wrong: the product and the words. They warp a logo on a mug and garble text. So each part of the job goes to the tool that can do it reliably:

| Step | Done by | Why |
|---|---|---|
| Cut the product out of its photo | Apple Vision (on-device subject lifting) | The product keeps its real pixels. Nothing generative touches it. |
| Write four concepts: headline, subline, button, scene | `qwen3.5:4b` through **Ollama**, with a JSON schema | Structured output; the prompt forbids invented claims (ratings, reviews, "best") unless they're in the brief. |
| Paint the backdrop for each concept | **FLUX.2 [klein] 4B** (Apache 2.0) through [mflux](https://github.com/mflux-community/mflux) on the Apple GPU | It only paints an empty scene, with room left for the product and the headline. |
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

- A Mac with Apple Silicon (tested on an M4 Pro with 24 GB of memory)
- Python 3.12
- [Ollama](https://ollama.com) running locally

On an M4 Pro a scene takes about 30 seconds, so a new ad set (copy plus four scenes) takes 3 to 4 minutes, and exporting all sizes about 1.5 minutes more.

## Setup

```sh
git clone https://github.com/vxkram/ad_template.git
cd ad_template
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

ollama pull qwen3.5:4b
.venv/bin/python -m adgen          # http://127.0.0.1:8010
```

The first ad set downloads the image model ([`mflux-community/flux2-klein-4b-mflux-q8`](https://huggingface.co/mflux-community/flux2-klein-4b-mflux-q8), about 9 GB) into the Hugging Face cache.

To try the interface without the image model, use flat gradient backdrops instead:

```sh
ADGEN_IMAGE_BACKEND=fake .venv/bin/python -m adgen
```

### Settings

| Variable | Default | |
|---|---|---|
| `ADGEN_COPY_MODEL` | `qwen3.5:4b` | Any Ollama chat model that supports structured output |
| `ADGEN_IMAGE_BACKEND` | `mflux` | `mflux`, `ollama` or `fake` |
| `ADGEN_IMAGE_STEPS` | `4` | Denoising steps for FLUX.2 [klein] |
| `ADGEN_OLLAMA_URL` | `http://localhost:11434` | |
| `ADGEN_DATA_DIR` | `./data` | Brand kit and ad sets, as plain files |

**Why not Ollama for the images too?** Ollama shipped experimental image generation (FLUX.2 [klein], Z-Image Turbo) in January 2026, then [removed it in v0.32.6](https://github.com/ollama/ollama/releases/tag/v0.32.6) while the engine is reworked. The `ollama` backend is kept for Ollama 0.32.5 and earlier, or for when it returns.

## Tests

```sh
.venv/bin/python -m pytest
```

52 tests cover the contrast maths, copy fitting for every format and headline style, the scrim on unreadable backgrounds, the copy clean-up, both Ollama clients (mocked), the Vision cutout on a real photo, and the whole API flow from upload to ZIP with placeholder scenes and canned copy.

## Project layout

```
adgen/
  app.py         HTTP API and static UI
  pipeline.py    background worker: cutout, copy, scenes, export
  copywriter.py  concepts from Ollama
  scenes.py      image backends: mflux, ollama, fake
  cutout.py      Apple Vision subject lifting
  layout.py      formats, text fitting, contrast, compositing
  store.py       brand kit and ad sets on disk
  static/        the web UI (no build step)
  fonts/         Inter, Archivo Black, DM Serif Display (SIL OFL)
tests/
```

## Licence

MIT. Bundled fonts are under the SIL Open Font License (licence files next to them).
