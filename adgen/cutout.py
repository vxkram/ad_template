"""Cut the product out of its photo so its real pixels go into the ad.

On macOS this uses Apple's Vision framework (the same subject lifting as
Photos' "Lift subject"), which needs no model download. Everywhere else it
uses rembg's IS-Net model (about 180 MB, downloaded on first use). A PNG that
already has transparency is used as-is, and when nothing finds a subject the
caller gets None and falls back to the full photo.
"""
from __future__ import annotations

import io

from PIL import Image


def has_transparency(img: Image.Image) -> bool:
    if img.mode not in ("RGBA", "LA"):
        return False
    return img.getchannel("A").getextrema()[0] < 250


def _vision_mask(img: Image.Image) -> Image.Image | None:
    try:
        import Quartz
        import Vision
        from Foundation import NSData
    except ImportError:
        return None

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    data = NSData.dataWithBytes_length_(buf.getvalue(), len(buf.getvalue()))

    request = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, _err = handler.performRequests_error_([request], None)
    if not ok or not request.results():
        return None
    obs = request.results()[0]
    pixbuf, _err = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
        obs.allInstances(), handler, None)
    if pixbuf is None:
        return None

    Quartz.CVPixelBufferLockBaseAddress(pixbuf, 0)
    try:
        w = Quartz.CVPixelBufferGetWidth(pixbuf)
        h = Quartz.CVPixelBufferGetHeight(pixbuf)
        stride = Quartz.CVPixelBufferGetBytesPerRow(pixbuf)
        raw = Quartz.CVPixelBufferGetBaseAddress(pixbuf).as_buffer(stride * h)
        # One float32 per pixel, 0..1.
        mask = Image.frombuffer("F", (w, h), bytes(raw), "raw", "F", stride, 1)
    finally:
        Quartz.CVPixelBufferUnlockBaseAddress(pixbuf, 0)
    return mask.point(lambda v: v * 255).convert("L").resize(img.size)


_rembg_session = None


def _rembg_mask(img: Image.Image) -> Image.Image | None:
    global _rembg_session
    try:
        from rembg import new_session, remove
    except ImportError:
        return None
    if _rembg_session is None:
        _rembg_session = new_session("isnet-general-use")
    return remove(img.convert("RGB"), session=_rembg_session, only_mask=True).convert("L")


def cut_out(img: Image.Image) -> Image.Image | None:
    """Return the product as RGBA cropped to its bounds, or None."""
    img = img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB")
    if has_transparency(img):
        rgba = img.convert("RGBA")
    else:
        mask = _vision_mask(img)
        if mask is None:
            mask = _rembg_mask(img)
        if mask is None:
            return None
        rgba = img.convert("RGBA")
        rgba.putalpha(mask)
    box = rgba.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
    return rgba.crop(box) if box else None
