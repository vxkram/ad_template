"""Compose a finished ad from a generated scene, the product cutout and copy.

Nothing here is generative: the product keeps its real pixels and the text is
set in real fonts, so the output is always sharp and on-brand. Each format has
a fixed layout (boxes as fractions of the canvas); the copy is sized to fit
its box, and a scrim is added behind it only when the scene would otherwise
fail WCAG's 4.5:1 contrast for text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

FONT_DIR = Path(__file__).parent / "fonts"

# Scene images are generated once per shape and cropped to each format.
SCENE_SIZES = {"square": (1024, 1024), "tall": (768, 1344), "wide": (1344, 704)}

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Layout:
    text: Box
    product: Box
    logo: Box | None = None
    cta: Box | None = None          # its own box; otherwise stacked under the text
    scrim: str = "top"              # which edge a scrim grows from: top or left
    subline: bool = True
    max_lines: int = 3


@dataclass(frozen=True)
class Format:
    key: str
    label: str
    size: tuple[int, int]
    scene: str
    layout: Layout


FORMATS: dict[str, Format] = {f.key: f for f in [
    Format("square", "Instagram / Facebook feed", (1080, 1080), "square", Layout(
        logo=(.07, .06, .32, .12), text=(.07, .15, .93, .45), product=(.17, .47, .83, .94))),
    Format("portrait", "Instagram portrait (4:5)", (1080, 1350), "tall", Layout(
        logo=(.07, .05, .32, .10), text=(.07, .13, .93, .43), product=(.14, .46, .86, .94))),
    # Instagram and TikTok cover roughly the top 14% and bottom 20% of a story
    # with their own UI, so everything sits between those.
    Format("story", "Instagram / TikTok story", (1080, 1920), "tall", Layout(
        logo=(.08, .14, .38, .18), text=(.08, .20, .92, .45), product=(.12, .47, .88, .79))),
    Format("landscape", "Facebook / LinkedIn link", (1200, 628), "wide", Layout(
        logo=(.05, .08, .26, .17), text=(.05, .22, .52, .92), product=(.56, .08, .95, .94),
        scrim="left")),
    Format("mrec", "Display 300×250", (300, 250), "square", Layout(
        text=(.07, .06, .93, .46), product=(.24, .50, .76, .96), subline=False, max_lines=2)),
    Format("leaderboard", "Display 728×90", (728, 90), "wide", Layout(
        logo=(.015, .2, .12, .8), product=(.13, .06, .25, .94), text=(.27, .12, .76, .88),
        cta=(.78, .22, .975, .78), scrim="left", subline=False, max_lines=2)),
]}

STYLES = {
    # headline font file, headline weight (variable fonts only)
    "modern": ("Inter.ttf", 800),
    "bold": ("ArchivoBlack-Regular.ttf", None),
    "elegant": ("DMSerifDisplay-Regular.ttf", None),
}


@dataclass
class Brand:
    name: str
    primary: str = "#E4572E"
    style: str = "modern"
    logo: Image.Image | None = field(default=None, repr=False)


@dataclass
class Copy:
    headline: str
    subline: str = ""
    cta: str = "Shop now"


# ── colour ──

def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _lin(c: float) -> float:
    c /= 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(rgb) -> float:
    r, g, b = rgb[:3]
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(l1: float, l2: float) -> float:
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


WHITE, INK = (255, 255, 255), (17, 17, 17)


def worst_contrast(region: Image.Image, text_rgb) -> float:
    """Contrast of the text against the background pixels least favourable to
    it (the 95th-percentile lightest for light text, 5th darkest for dark)."""
    small = region.convert("RGB").resize((48, 48))
    lums = sorted(luminance(p) for p in small.get_flattened_data())
    tl = luminance(text_rgb)
    worst = lums[int(len(lums) * 0.95)] if tl > 0.5 else lums[int(len(lums) * 0.05)]
    return contrast(tl, worst)


def pick_text_color(region: Image.Image):
    return max((WHITE, INK), key=lambda c: worst_contrast(region, c))


# ── fonts and text ──

def font(file: str, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONT_DIR / file), max(size, 6))
    if weight is not None:
        axes = f.get_variation_axes()
        f.set_variation_by_axes([min(max(32, a["minimum"]), a["maximum"]) if a["name"] == b"Optical size"
                                 else weight for a in axes])
    return f


def wrap(text: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if f.getlength(trial) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


@dataclass
class TextPlan:
    head_font: ImageFont.FreeTypeFont
    head_lines: list[str]
    sub_font: ImageFont.FreeTypeFont
    sub_lines: list[str]
    cta_font: ImageFont.FreeTypeFont
    gap: int
    height: int


def _line_h(f: ImageFont.FreeTypeFont, k: float = 1.12) -> int:
    asc, desc = f.getmetrics()
    return int((asc + desc) * k)


def plan_text(copy: Copy, brand: Brand, layout: Layout, w: int, h: int, stacked_cta: bool) -> TextPlan:
    """Largest headline size at which headline, subline and (if stacked) the
    button all fit the box without breaking a word across lines."""
    head_file, head_weight = STYLES.get(brand.style, STYLES["modern"])
    size = int(h * 0.42)
    while True:
        hf = font(head_file, size, head_weight)
        sf = font("Inter.ttf", int(size * 0.44), 450)
        cf = font("Inter.ttf", int(size * 0.40), 650)
        head = wrap(copy.headline, hf, w)
        sub = wrap(copy.subline, sf, w) if layout.subline and copy.subline else []
        gap = int(size * 0.32)
        total = len(head) * _line_h(hf, 1.05)
        if sub:
            total += gap + len(sub) * _line_h(sf, 1.3)
        if stacked_cta:
            total += gap + int(cf.size * 2.6)
        widest = max([hf.getlength(word) for word in copy.headline.split()] or [0])
        fits = (len(head) <= layout.max_lines and len(sub) <= 3
                and total <= h and widest <= w)
        if fits or size <= 8:
            return TextPlan(hf, head, sf, sub, cf, gap, total)
        size = int(size * 0.94)


# ── drawing ──

def cover(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), size, Image.LANCZOS)


def px(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    W, H = size
    return int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)


def add_scrim(canvas: Image.Image, area: tuple[int, int, int, int], side: str,
              rgb, alpha: float) -> Image.Image:
    """Gradient from the canvas edge that fully covers `area` then fades out."""
    W, H = canvas.size
    x0, y0, x1, y1 = area
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    if side == "left":
        solid, fade = x1, int(min(W - x1, (x1 - x0) * 0.6))
        for x in range(solid + fade):
            a = 1.0 if x <= solid else 1 - (x - solid) / max(fade, 1)
            d.line([(x, 0), (x, H)], fill=int(255 * alpha * a))
    else:
        solid, fade = y1, int(min(H - y1, (y1 - y0) * 0.6))
        for y in range(solid + fade):
            a = 1.0 if y <= solid else 1 - (y - solid) / max(fade, 1)
            d.line([(0, y), (W, y)], fill=int(255 * alpha * a))
    layer = Image.new("RGB", (W, H), rgb)
    return Image.composite(layer, canvas, mask)


def place_product(canvas: Image.Image, product: Image.Image, box, is_cutout: bool) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    p = product.convert("RGBA")
    scale = min(bw / p.width, bh / p.height)
    p = p.resize((max(1, int(p.width * scale)), max(1, int(p.height * scale))), Image.LANCZOS)
    px0 = x0 + (bw - p.width) // 2
    py0 = y1 - p.height                       # sits on the bottom of its box

    if not is_cutout:                          # whole photo: rounded card
        r = max(4, p.width // 24)
        m = Image.new("L", p.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, p.width - 1, p.height - 1], r, fill=255)
        p.putalpha(m)

    # Soft contact shadow on the ground plus a faint drop shadow of the shape.
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    ew, eh = int(p.width * 0.86), max(4, int(p.width * 0.07))
    cx, cy = px0 + p.width // 2, py0 + p.height
    sd.ellipse([cx - ew // 2, cy - eh // 2, cx + ew // 2, cy + eh // 2], fill=(0, 0, 0, 110))
    drop = Image.new("RGBA", p.size, (0, 0, 0, 0))
    drop.putalpha(p.getchannel("A").point(lambda a: a * 0.28))
    off = max(2, p.width // 60)
    shadow.alpha_composite(drop, (px0 + off, py0 + off * 2))
    shadow = shadow.filter(ImageFilter.GaussianBlur(max(2, p.width // 40)))

    base = canvas.convert("RGBA")
    base.alpha_composite(shadow)
    base.alpha_composite(p, (px0, py0))
    canvas.paste(base.convert("RGB"))


def draw_button(d: ImageDraw.ImageDraw, x: int, y: int, text: str, f, fill_rgb,
                max_w: int | None = None, h: int | None = None, center_in: int | None = None):
    pad_x = int(f.size * 1.1)
    bh = h or int(f.size * 2.4)
    tw = f.getlength(text)
    bw = int(tw + pad_x * 2)
    if max_w and bw > max_w:
        bw = max_w
    if center_in is not None:
        x = x + (center_in - bw) // 2
    fg = max((WHITE, INK), key=lambda c: contrast(luminance(c), luminance(fill_rgb)))
    d.rounded_rectangle([x, y, x + bw, y + bh], bh // 2, fill=fill_rgb)
    d.text((x + bw / 2, y + bh / 2), text, font=f, fill=fg, anchor="mm")
    return bh


def render(fmt: Format, scene: Image.Image, product: Image.Image, is_cutout: bool,
           copy: Copy, brand: Brand) -> Image.Image:
    W, H = fmt.size
    L = fmt.layout
    canvas = cover(scene, (W, H))

    tx0, ty0, tx1, ty1 = px(L.text, (W, H))
    plan = plan_text(copy, brand, L, tx1 - tx0, ty1 - ty0, stacked_cta=L.cta is None)

    # Readability: choose light or dark text for this scene, then darken or
    # lighten behind it only as much as needed to reach 4.5:1.
    used = (tx0, ty0, tx1, ty0 + plan.height)
    if L.logo:
        lx0, ly0, lx1, ly1 = px(L.logo, (W, H))
        used = (min(used[0], lx0), min(used[1], ly0), max(used[2], lx1), used[3])
    color = pick_text_color(canvas.crop(used))
    scrim_rgb = (0, 0, 0) if color == WHITE else (255, 255, 255)
    alpha, base = 0.0, canvas
    while worst_contrast(canvas.crop(used), color) < 4.5 and alpha < 0.9:
        alpha += 0.08
        canvas = add_scrim(base, used, L.scrim, scrim_rgb, alpha)

    place_product(canvas, product, px(L.product, (W, H)), is_cutout)

    d = ImageDraw.Draw(canvas)
    if L.logo:
        lx0, ly0, lx1, ly1 = px(L.logo, (W, H))
        if brand.logo is not None:
            logo = brand.logo.convert("RGBA")
            logo.thumbnail((lx1 - lx0, ly1 - ly0), Image.LANCZOS)
            canvas.paste(logo, (lx0, ly0 + (ly1 - ly0 - logo.height) // 2), logo)
        else:
            wf = font("Inter.ttf", int((ly1 - ly0) * 0.62), 750)
            while wf.getlength(brand.name.upper()) > (lx1 - lx0) and wf.size > 6:
                wf = font("Inter.ttf", wf.size - 1, 750)
            d.text((lx0, (ly0 + ly1) // 2), brand.name.upper(), font=wf, fill=color, anchor="lm")

    y = ty0
    for line in plan.head_lines:
        d.text((tx0, y), line, font=plan.head_font, fill=color)
        y += _line_h(plan.head_font, 1.05)
    if plan.sub_lines:
        y += plan.gap
        sub_color = color if color == INK else (235, 235, 235)
        for line in plan.sub_lines:
            d.text((tx0, y), line, font=plan.sub_font, fill=sub_color)
            y += _line_h(plan.sub_font, 1.3)

    primary = hex_rgb(brand.primary)
    if L.cta is None:
        draw_button(d, tx0, y + plan.gap, copy.cta, plan.cta_font, primary, max_w=tx1 - tx0)
    else:
        cx0, cy0, cx1, cy1 = px(L.cta, (W, H))
        f = font("Inter.ttf", int((cy1 - cy0) * 0.42), 650)
        while f.getlength(copy.cta) > (cx1 - cx0) * 0.8 and f.size > 6:
            f = font("Inter.ttf", f.size - 1, 650)
        draw_button(d, cx0, cy0, copy.cta, f, primary, h=cy1 - cy0, center_in=cx1 - cx0)
    return canvas
