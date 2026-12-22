"""Prepare JPEG bytes for the VLM: fit long edge to a target (up or down).

Crop padding is applied earlier (presence crop); this only rescales the JPEG
that will be posted to llama-server.
"""
from __future__ import annotations

from io import BytesIO


def fit_long_edge_jpeg(jpeg: bytes, edge: int) -> tuple[bytes, tuple[int, int]]:
    """Scale so max(w, h) == edge (downscale if larger, upscale if smaller).

    If edge <= 0, returns the original bytes and size unchanged.
    """
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as img:
        img = img.convert("RGB")
        w, h = img.size
        if edge <= 0:
            return jpeg, (w, h)
        long = max(w, h)
        if long == edge:
            return jpeg, (w, h)
        scale = edge / float(long)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        # Ensure the long edge lands on target after rounding.
        if nw >= nh:
            nw = edge
        else:
            nh = edge
        out = img.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = BytesIO()
        out.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue(), (nw, nh)
