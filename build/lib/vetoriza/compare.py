"""Render SVG and compare against the original image."""
from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import resvg_py
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _bg_hex(bg) -> str | None:
    if bg is None:
        return None
    if isinstance(bg, str):
        return bg
    a = np.asarray(bg)
    if a.ndim == 1:
        return "#%02x%02x%02x" % tuple(int(v) for v in a[:3])
    return None


def render_svg(svg_text: str, width: int, height: int, background=None) -> np.ndarray:
    """Render SVG at exact pixel size -> RGB uint8. background: None (white), hex, color tuple or RGB array."""
    solid = _bg_hex(background)
    png = resvg_py.svg_to_bytes(svg_string=svg_text, width=int(width), height=int(height),
                                background=solid if solid else None)
    im = Image.open(io.BytesIO(bytes(png))).convert("RGBA")
    if im.size != (width, height):
        im = im.resize((width, height), Image.LANCZOS)
    rgba = np.asarray(im).astype(np.float32)
    a = rgba[..., 3:4] / 255.0
    if isinstance(background, np.ndarray) and background.ndim == 3:
        base = background.astype(np.float32)
    else:
        base = np.full_like(rgba[..., :3], 255.0)
    return np.clip(rgba[..., :3] * a + base * (1 - a), 0, 255).round().astype(np.uint8)


def delta_e(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel CIEDE2000 map."""
    return deltaE_ciede2000(rgb2lab(a), rgb2lab(b))


def metrics(original_rgb, rendered_rgb, mask=None, bg=None, fg_thresh: float = 8.0) -> dict:
    """SSIM, PSNR, mean/p95 dE2000 (over mask if given), IoU of foreground if mask given.

    bg: optional RGB array/color; rendered foreground = dE(rendered, bg) > fg_thresh.
    """
    o, r = original_rgb, rendered_rgb
    de = delta_e(o, r)
    sel = mask.astype(bool) if mask is not None else np.ones(de.shape, bool)
    out = {
        "ssim": float(structural_similarity(o, r, channel_axis=2)),
        "psnr": float(peak_signal_noise_ratio(o, r, data_range=255)),
        "de_mean": float(de[sel].mean()) if sel.any() else 0.0,
        "de_p95": float(np.percentile(de[sel], 95)) if sel.any() else 0.0,
    }
    if mask is not None and bg is not None:
        bgarr = bg if isinstance(bg, np.ndarray) and bg.ndim == 3 else \
            np.broadcast_to(np.array(Image.new("RGB", (1, 1), _bg_hex(bg))).reshape(1, 1, 3), o.shape)
        fg = delta_e(r, bgarr) > fg_thresh
        m = mask.astype(bool)
        union = (fg | m).sum()
        out["iou"] = float((fg & m).sum() / union) if union else 1.0
    return out


def diff_heatmap(original, rendered, out_path, scale: int = 2, vmax: float = 20.0) -> np.ndarray:
    """Write original | rendered | dE heatmap panels as PNG."""
    de = np.clip(delta_e(original, rendered) / vmax, 0, 1)
    heat = cv2.applyColorMap((de * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    panel = np.concatenate([original, rendered, heat], axis=1)
    if scale != 1:
        panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(out_path)
    return panel


def report(original, svg_path, bg=None, mask=None, crop=None, out_prefix="work/report", scale: int = 2) -> dict:
    """Render svg_path, compute metrics (optionally in crop=(x0,y0,x1,y1)), write heatmap PNG and JSON."""
    h, w = original.shape[:2]
    rendered = render_svg(Path(svg_path).read_text(encoding="utf-8"), w, h, background=bg)
    o, r, m = original, rendered, mask
    bgc = bg
    if crop is not None:
        x0, y0, x1, y1 = crop
        o, r = o[y0:y1, x0:x1], r[y0:y1, x0:x1]
        m = m[y0:y1, x0:x1] if m is not None else None
        if isinstance(bg, np.ndarray) and bg.ndim == 3:
            bgc = bg[y0:y1, x0:x1]
    res = metrics(o, r, m, bg=bgc)
    diff_heatmap(o, r, f"{out_prefix}_heatmap.png", scale=scale)
    Image.fromarray(r).save(f"{out_prefix}_render.png")
    Path(f"{out_prefix}.json").write_text(json.dumps(res, indent=2))
    return res
