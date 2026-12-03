"""Segmentation of a foreground mask into elements / row bands."""
from __future__ import annotations

import cv2
import numpy as np


def find_elements(mask: np.ndarray, gap: int = 12, min_area: int = 50) -> list[dict]:
    """Group foreground into elements (connectivity after dilation by `gap`).

    Returns dicts {bbox:(x0,y0,x1,y1) exclusive end, area, mask_crop}, sorted
    top-to-bottom then left-to-right. bbox is of the undilated pixels.
    """
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    dil = cv2.dilate(m, k) if gap > 0 else m
    n, cc = cv2.connectedComponents(dil, connectivity=8)
    out = []
    for i in range(1, n):
        comp = (cc == i) & mask.astype(bool)
        area = int(comp.sum())
        if area < min_area:
            continue
        ys, xs = np.nonzero(comp)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        out.append({"bbox": (x0, y0, x1, y1), "area": area,
                    "mask_crop": comp[y0:y1, x0:x1].copy()})
    out.sort(key=lambda e: (e["bbox"][1], e["bbox"][0]))
    return out


def split_rows(mask: np.ndarray, min_gap: int = 8) -> list[tuple[int, int]]:
    """Split mask into horizontal bands separated by >= min_gap empty rows.
    Returns list of (y0, y1) with y1 exclusive."""
    rows = mask.any(axis=1)
    bands, start, last = [], None, None
    for y, v in enumerate(rows):
        if v:
            if start is None:
                start = y
            elif y - last > min_gap:
                bands.append((start, last + 1))
                start = y
            last = y
    if start is not None:
        bands.append((start, last + 1))
    return bands


def crop(img: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 0) -> np.ndarray:
    """Crop img to bbox (x0,y0,x1,y1) with padding, clamped to image bounds."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = bbox
    return img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]


def group_logos(parts: list[dict], shape, ratio: float = 1.4, small_frac: float = 0.03) -> list[list[int]]:
    """Agrupa partes em logos por single-linkage: ordena as distâncias de fusão (MST) e corta no
    MAIOR salto relativo (d[k+1]/d[k] >= ratio). Ex.: letras a 25px, wordmark-slogan a 31px,
    ícone a 51px -> corte entre 31 e 51 -> {ícone}, {wordmark+slogan}. Sem salto claro -> 1 logo."""
    n = len(parts)
    if n <= 1:
        return [list(range(n))]
    H, W = shape[:2]
    dts = []
    for p in parts:
        m = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = p["bbox"]
        m[y0:y1, x0:x1] = p["mask_crop"].astype(np.uint8)
        dts.append((cv2.distanceTransform(1 - m, cv2.DIST_L2, 5), m.astype(bool)))
    pairs = sorted((float(dts[i][0][dts[j][1]].min()), i, j) for i in range(n) for j in range(i + 1, n))
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    merges = []
    for d, i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj; merges.append(d)
    cut = None
    if len(merges) >= 2:
        rs = [merges[k + 1] / max(merges[k], 1.0) for k in range(len(merges) - 1)]
        k = int(np.argmax(rs))
        if rs[k] >= ratio:
            cut = (merges[k] + merges[k + 1]) / 2
    parent = list(range(n))
    for d, i, j in pairs:
        if cut is not None and d >= cut:
            break
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    # grupos minúsculos (pontos "•", acentos, ruído) não são logos: juntam-se ao grupo mais próximo
    gl = list(groups.values())
    area = lambda g: sum(parts[i]["area"] for i in g)
    big = max(area(g) for g in gl)
    changed = True
    while changed and len(gl) > 1:
        changed = False
        for g in sorted(gl, key=area):
            if area(g) < small_frac * big:
                others = [h for h in gl if h is not g]
                near = min(others, key=lambda h: min(float(dts[i][0][dts[j][1]].min())
                                                     for i in g for j in h))
                near.extend(g); gl.remove(g); changed = True
                break
    groups = {k: g for k, g in enumerate(gl)}
    return sorted(groups.values(), key=lambda g: (min(parts[i]["bbox"][1] for i in g),
                                                   min(parts[i]["bbox"][0] for i in g)))
