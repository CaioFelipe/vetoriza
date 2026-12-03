"""Gradient fitting (flat / linear / radial) over masked pixels."""
from __future__ import annotations

import numpy as np

_MAX_PIX = 30000
_NBINS = 32


def _hex(c) -> str:
    c = np.clip(np.round(np.asarray(c, float)), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def mean_color(img: np.ndarray, mask: np.ndarray | None = None) -> str:
    """Mean color of masked pixels as '#rrggbb'."""
    px = img[mask.astype(bool)] if mask is not None else img.reshape(-1, 3)
    return _hex(px.mean(0)) if len(px) else "#000000"


def _collect(img, mask, weights, seed=0):
    ys, xs = np.nonzero(mask)
    cols = img[ys, xs].astype(np.float64)
    w = np.ones(len(ys)) if weights is None else np.asarray(weights, float)[ys, xs]
    if len(ys) > _MAX_PIX:
        idx = np.random.default_rng(seed).choice(len(ys), _MAX_PIX, replace=False)
        ys, xs, cols, w = ys[idx], xs[idx], cols[idx], w[idx]
    return xs.astype(np.float64), ys.astype(np.float64), cols, w


def _binned_residual(t, cols, w, nb=_NBINS) -> float:
    b = np.minimum((t * nb).astype(int), nb - 1)
    sw = np.bincount(b, w, nb)
    tot = 0.0
    for ch in range(3):
        s1 = np.bincount(b, w * cols[:, ch], nb)
        s2 = np.bincount(b, w * cols[:, ch] ** 2, nb)
        tot += np.sum(s2 - np.where(sw > 0, s1 ** 2 / np.maximum(sw, 1e-12), 0))
    return tot / max(w.sum() * 3, 1e-12)


def _fit_stops(t, cols, w, n_stops):
    """Least-squares piecewise-linear color(t) with uniform knots (hat basis)."""
    n_stops = max(2, n_stops)
    knots = np.linspace(0, 1, n_stops)
    B = np.zeros((len(t), n_stops))
    pos = np.clip(t, 0, 1) * (n_stops - 1)
    i0 = np.minimum(pos.astype(int), n_stops - 2)
    f = pos - i0
    B[np.arange(len(t)), i0] = 1 - f
    B[np.arange(len(t)), i0 + 1] = f
    sw = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(B * sw, cols * sw, rcond=None)
    coef = np.clip(coef, 0, 255)
    pred = B @ coef
    rmse = float(np.sqrt(np.sum(w[:, None] * (pred - cols) ** 2) / (w.sum() * 3)))
    return [(float(k), _hex(c)) for k, c in zip(knots, coef)], rmse


def fit_linear_gradient(img_rgb, mask, n_stops: int = 3, weights=None) -> dict:
    """Fit a linear gradient (userSpaceOnUse coords) to masked pixels.

    Returns {"x1","y1","x2","y2","stops":[(offset,"#rrggbb")],"rmse"}.
    """
    x, y, cols, w = _collect(img_rgb, mask.astype(bool), weights)
    if len(x) == 0:
        return {"x1": 0, "y1": 0, "x2": 1, "y2": 0, "stops": [(0, "#000000"), (1, "#000000")], "rmse": 0.0}
    best = None
    for ang in np.arange(0, 180, 5.0):
        a = np.deg2rad(ang)
        p = x * np.cos(a) + y * np.sin(a)
        lo, hi = p.min(), p.max()
        if hi - lo < 1e-6:
            continue
        r = _binned_residual((p - lo) / (hi - lo), cols, w)
        if best is None or r < best[0]:
            best = (r, ang)
    # refine +-4 deg by 1
    if best:
        for ang in np.arange(best[1] - 4, best[1] + 5, 1.0):
            a = np.deg2rad(ang)
            p = x * np.cos(a) + y * np.sin(a)
            lo, hi = p.min(), p.max()
            if hi - lo < 1e-6:
                continue
            r = _binned_residual((p - lo) / (hi - lo), cols, w)
            if r < best[0]:
                best = (r, ang)
    ang = best[1] if best else 0.0
    a = np.deg2rad(ang)
    dx, dy = np.cos(a), np.sin(a)
    p = x * dx + y * dy
    lo, hi = p.min(), p.max()
    span = max(hi - lo, 1e-6)
    stops, rmse = _fit_stops((p - lo) / span, cols, w, n_stops)
    # axis through the mask centroid, endpoints at projection extent
    cx, cy = x.mean(), y.mean()
    pc = cx * dx + cy * dy
    return {
        "x1": float(cx + (lo - pc) * dx), "y1": float(cy + (lo - pc) * dy),
        "x2": float(cx + (hi - pc) * dx), "y2": float(cy + (hi - pc) * dy),
        "stops": stops, "rmse": rmse, "angle": float(ang),
    }


def fit_radial_gradient(img_rgb, mask, n_stops: int = 3, weights=None) -> dict:
    """Fit a radial gradient {"cx","cy","r","stops","rmse"}; center searched on a coarse grid then refined."""
    x, y, cols, w = _collect(img_rgb, mask.astype(bool), weights)
    if len(x) == 0:
        return {"cx": 0, "cy": 0, "r": 1, "stops": [(0, "#000000"), (1, "#000000")], "rmse": 0.0}
    x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
    W, H = max(x1 - x0, 1), max(y1 - y0, 1)

    def res(cx, cy):
        d = np.hypot(x - cx, y - cy)
        r = max(d.max(), 1e-6)
        return _binned_residual(d / r, cols, w), r

    best = None
    for gx in np.linspace(x0 - 0.25 * W, x1 + 0.25 * W, 9):
        for gy in np.linspace(y0 - 0.25 * H, y1 + 0.25 * H, 9):
            r, rad = res(gx, gy)
            if best is None or r < best[0]:
                best = (r, gx, gy)
    step = max(W, H) / 16
    for _ in range(3):
        _, bx, by = best
        for gx in bx + step * np.array([-1, -.5, 0, .5, 1]):
            for gy in by + step * np.array([-1, -.5, 0, .5, 1]):
                r, rad = res(gx, gy)
                if r < best[0]:
                    best = (r, gx, gy)
        step /= 3
    _, cx, cy = best
    d = np.hypot(x - cx, y - cy)
    rad = max(d.max(), 1e-6)
    stops, rmse = _fit_stops(d / rad, cols, w, n_stops)
    return {"cx": float(cx), "cy": float(cy), "r": float(rad), "stops": stops, "rmse": rmse}


def fit_best(img_rgb, mask, max_stops: int = 4, tol: float = 4.0, weights=None) -> dict:
    """Pick flat / linear / radial with the fewest stops within `tol` rmse of the best fit."""
    m = mask.astype(bool)
    x, y, cols, w = _collect(img_rgb, m, weights)
    mean = (cols * w[:, None]).sum(0) / max(w.sum(), 1e-12)
    flat_rmse = float(np.sqrt(np.sum(w[:, None] * (cols - mean) ** 2) / (w.sum() * 3)))
    cands = [{"type": "flat", "color": _hex(mean), "rmse": flat_rmse, "stops": [(0.0, _hex(mean))]}]
    for n in range(2, max_stops + 1):
        l = fit_linear_gradient(img_rgb, m, n, weights)
        l["type"] = "linear"
        r = fit_radial_gradient(img_rgb, m, n, weights)
        r["type"] = "radial"
        cands += [l, r]
    best = min(c["rmse"] for c in cands)
    for c in cands:  # ordered by complexity
        if c["rmse"] <= best + tol:
            return c
    return cands[0]
