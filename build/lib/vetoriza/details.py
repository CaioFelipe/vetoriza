"""Camada de detalhe: brilhos e sombras (linhas de chanfro, dobras) por resíduo.

Compara o original com o render da camada suave; onde o original é mais claro/escuro em
estruturas finas, cria traços brancos/escuros SEMITRANSPARENTES (opacidade estimada dos
pixels), que herdam a cor da fita por baixo — como um designer faz highlights.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage import color

from .pipeline import split_along_stroke
from .svgbuild import SvgDoc
from .trace import trace_soft_alpha

DETAIL_SMOOTH = 0.6


def _luma(rgb: np.ndarray) -> np.ndarray:
    return color.rgb2lab(rgb)[..., 0]


def detail_masks(img, rendered, alpha, bbox, thresh=4.0, min_area=12, inner_erode=1):
    """Retorna (bright_mask, dark_mask) bool no espaço da imagem inteira."""
    x0, y0, x1, y1 = bbox
    d = _luma(img[y0:y1, x0:x1]) - _luma(rendered[y0:y1, x0:x1])
    d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 0.8)
    inner = (alpha[y0:y1, x0:x1] > 0.95).astype(np.uint8)
    if inner_erode:
        inner = cv2.erode(inner, np.ones((2 * inner_erode + 1,) * 2, np.uint8))
    out = []
    for sign in (1, -1):
        m = ((sign * d) > thresh) & inner.astype(bool)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m, bool)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= min_area:
                keep |= lab == i
        full = np.zeros(alpha.shape, bool)
        full[y0:y1, x0:x1] = keep
        out.append(full)
    return out[0], out[1]


def _opacity(img, rendered, seg, paint):
    """Opacidade a em  img ≈ (1-a)·render + a·paint  (mínimos quadrados nos pixels do seg)."""
    I = img[seg].astype(np.float32); R = rendered[seg].astype(np.float32)
    P = np.asarray(paint, np.float32)[None]
    num = ((I - R) * (P - R)).sum(); den = ((P - R) ** 2).sum() + 1e-6
    return float(np.clip(num / den, 0.0, 0.95))


def add_details(doc: SvgDoc, img, rendered, alpha, bbox, gid: str, clip_url: str,
                thresh: float = 4.0, min_area: int = 12, spacing: float = 22.0,
                upsample: int = 6, feather: float = 0.7, shadow_rgb=None,
                min_opacity: float = 0.06) -> dict:
    """Adiciona brilhos (branco) e sombras (shadow_rgb) semitransparentes por cima, no clip."""
    bright, dark = detail_masks(img, rendered, alpha, bbox, thresh, min_area)
    if shadow_rgb is None:  # cor de sombra = tom mais escuro do próprio elemento
        inside = alpha > 0.95
        lum = _luma(img)[inside]
        shadow_rgb = img[inside][lum <= np.percentile(lum, 1)].mean(0) * 0.6
    sh_hex = "#%02x%02x%02x" % tuple(int(v) for v in shadow_rgb)
    x0, y0, x1, y1 = bbox
    doc.defs.append(f'<filter id="{gid}-feather" x="-10%" y="-10%" width="120%" height="120%">'
                    f'<feGaussianBlur stdDeviation="{feather}"/></filter>')
    doc._emit(f'<g clip-path="{clip_url}" filter="url(#{gid}-feather)">'); doc._stack.append("g")
    stats = {"bright": 0, "dark": 0}
    for kind, mask, paint, hexc in (("bright", bright, (255, 255, 255), "#ffffff"),
                                    ("dark", dark, shadow_rgb, sh_hex)):
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        for c in range(1, n):
            comp = lab == c
            for j, seg in enumerate(split_along_stroke(comp, spacing=spacing, min_area=min_area)):
                a = _opacity(img, rendered, seg, paint)
                if a < min_opacity:
                    continue
                r = cv2.GaussianBlur(seg[y0:y1, x0:x1].astype(np.float32), (0, 0), DETAIL_SMOOTH)
                d = trace_soft_alpha(r, 0.45, upsample, offset=(x0, y0), smooth=0.4,
                                     opttolerance=0.5, alphamax=1.2, turdsize=upsample * upsample * 3)
                if d.strip():
                    doc.add_path(d, hexc, opacity=round(a, 3), id=f"{gid}-{kind[0]}{c}-{j}")
                    stats[kind] += 1
    doc._stack.pop(); doc._emit("</g>")
    return stats
