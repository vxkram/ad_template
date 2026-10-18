import pytest
from PIL import Image, ImageDraw

from adgen.layout import (FORMATS, INK, STYLES, WHITE, Brand, Copy, contrast, luminance,
                          pick_text_color, plan_text, px, render, worst_contrast)

COPY = Copy("Mornings, made warmer", "Hand-glazed stoneware mugs. 20% off this week only.", "Shop the sale")


def product():
    img = Image.new("RGBA", (300, 260), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([40, 20, 260, 250], fill=(200, 30, 30, 255))
    return img


def test_contrast_math_matches_wcag():
    assert contrast(luminance(WHITE), luminance((0, 0, 0))) == pytest.approx(21, rel=1e-3)
    assert contrast(luminance((119, 119, 119)), luminance(WHITE)) == pytest.approx(4.48, abs=0.02)


def test_text_colour_follows_the_background():
    assert pick_text_color(Image.new("RGB", (50, 50), (20, 20, 30))) == WHITE
    assert pick_text_color(Image.new("RGB", (50, 50), (240, 235, 220))) == INK


@pytest.mark.parametrize("key", FORMATS)
@pytest.mark.parametrize("style", STYLES)
def test_every_format_renders_at_its_size(key, style):
    fmt = FORMATS[key]
    out = render(fmt, Image.new("RGB", (1024, 1024), (90, 120, 160)), product(), True,
                 COPY, Brand("Kiln & Co", "#1F6F5C", style))
    assert out.size == fmt.size


@pytest.mark.parametrize("key", FORMATS)
def test_copy_fits_its_box(key):
    fmt = FORMATS[key]
    x0, y0, x1, y1 = px(fmt.layout.text, fmt.size)
    plan = plan_text(Copy("An unusually long headline that has to wrap a few times", COPY.subline, COPY.cta),
                     Brand("B"), fmt.layout, x1 - x0, y1 - y0, stacked_cta=fmt.layout.cta is None)
    assert plan.height <= y1 - y0
    assert len(plan.head_lines) <= fmt.layout.max_lines
    assert all(plan.head_font.getlength(line) <= x1 - x0 for line in plan.head_lines)


def test_busy_background_gets_a_scrim_until_text_is_readable():
    # Black and white stripes: neither text colour is readable on it as is.
    scene = Image.new("RGB", (1024, 1024), "white")
    d = ImageDraw.Draw(scene)
    for x in range(0, 1024, 32):
        d.rectangle([x, 0, x + 15, 1024], fill="black")
    fmt = FORMATS["square"]
    assert worst_contrast(scene.resize(fmt.size), WHITE) < 4.5
    assert worst_contrast(scene.resize(fmt.size), INK) < 4.5

    out = render(fmt, scene, product(), True, Copy("", "", "Go"), Brand("B"))
    # Empty headline, so the text area holds only the scrimmed background.
    area = out.crop(px((.07, .15, .93, .2), fmt.size))
    assert max(worst_contrast(area, WHITE), worst_contrast(area, INK)) >= 4.5


def test_plain_light_background_needs_no_scrim():
    scene = Image.new("RGB", (1024, 1024), (245, 240, 230))
    out = render(FORMATS["square"], scene, product(), True, Copy("", "", "Go"), Brand("B"))
    assert out.getpixel((540, 200)) == (245, 240, 230)


def test_logo_replaces_the_wordmark():
    logo = Image.new("RGBA", (200, 80), (0, 0, 255, 255))
    out = render(FORMATS["square"], Image.new("RGB", (1024, 1024), "white"), product(), True,
                 COPY, Brand("B", logo=logo))
    x0, y0, x1, y1 = px(FORMATS["square"].layout.logo, (1080, 1080))
    assert out.getpixel((x0 + 5, (y0 + y1) // 2)) == (0, 0, 255)


def test_whole_photo_is_used_when_there_is_no_cutout():
    photo = Image.new("RGB", (400, 300), (10, 200, 10))
    out = render(FORMATS["square"], Image.new("RGB", (1024, 1024), "white"), photo, False, COPY, Brand("B"))
    x0, y0, x1, y1 = px(FORMATS["square"].layout.product, (1080, 1080))
    assert out.getpixel(((x0 + x1) // 2, y1 - 40)) == (10, 200, 10)
