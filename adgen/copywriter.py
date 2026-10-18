"""Ad copy and scene descriptions from a local LLM through Ollama."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

import httpx

from . import config

N_CONCEPTS = 4

SYSTEM = """You are a senior performance-marketing copywriter and art director.
Write {n} distinct ad concepts for the product, each from a different angle
(for example: the main benefit, the feeling it gives, the offer, a use moment).

Rules:
- headline: at most 6 words. Punchy. No quotes, emojis or hashtags.
- subline: at most 14 words, concrete. Include the offer if the brief has one.
- cta: 2 or 3 words, an action.
- Never invent facts: no ratings, reviews, customer counts, awards, prices,
  discounts or claims like "best" or "everyone loves" unless the brief says so.
- scene: one sentence describing a photographic backdrop: setting, surface,
  lighting, mood and colour palette. The product is added afterwards, so the
  scene must not contain the product, people, text or logos. It needs an empty
  surface in the lower middle for the product to stand on, and calm,
  uncluttered space in the upper part for the headline."""

SCHEMA = {
    "type": "object",
    "properties": {"concepts": {
        "type": "array", "minItems": N_CONCEPTS, "maxItems": N_CONCEPTS,
        "items": {"type": "object", "properties": {
            "angle": {"type": "string"}, "headline": {"type": "string"},
            "subline": {"type": "string"}, "cta": {"type": "string"},
            "scene": {"type": "string"}},
            "required": ["angle", "headline", "subline", "cta", "scene"]}}},
    "required": ["concepts"],
}


@dataclass
class Concept:
    angle: str
    headline: str
    subline: str
    cta: str
    scene: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clip_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n])


def clean(raw: dict) -> Concept:
    """Small models drift on length and punctuation; hold them to the brief."""
    def tidy(s: str) -> str:
        return re.sub(r"\s+", " ", str(s)).strip().strip('"“”')

    headline = _clip_words(tidy(raw.get("headline", "")), 7).rstrip(".")
    cta = _clip_words(tidy(raw.get("cta", "")), 3).rstrip(".!") or "Shop now"
    return Concept(
        angle=tidy(raw.get("angle", "")).lower(),
        headline=headline,
        subline=_clip_words(tidy(raw.get("subline", "")), 18),
        cta=cta,
        scene=tidy(raw.get("scene", "")),
    )


def user_prompt(brand: str, product: str, brief: str) -> str:
    return f"Brand: {brand}\nProduct: {product}\nBrief: {brief or 'none given'}"


def write_concepts(brand: str, product: str, brief: str,
                   client: httpx.Client | None = None) -> list[Concept]:
    client = client or httpx.Client(timeout=300)
    r = client.post(f"{config.OLLAMA_URL}/api/chat", json={
        "model": config.COPY_MODEL,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "options": {"temperature": 0.9},
        "messages": [
            {"role": "system", "content": SYSTEM.format(n=N_CONCEPTS)},
            {"role": "user", "content": user_prompt(brand, product, brief)},
        ],
    })
    r.raise_for_status()
    data = json.loads(r.json()["message"]["content"])
    concepts = [clean(c) for c in data.get("concepts", [])]
    concepts = [c for c in concepts if c.headline and c.scene]
    if not concepts:
        raise ValueError("The copy model returned no usable concepts")
    return concepts
