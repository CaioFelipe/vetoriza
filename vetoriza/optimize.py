"""Joint differentiable optimisation of gradient fills with FIXED geometry.

Render model (matches SVG): per layer a linear (userSpaceOnUse, pad) or radial
gradient evaluated at pixel centres, sRGB interpolation, source-over compositing
in paint order. Because masks are fixed, compositing is linear in the layer colours:
out = sum_i W_i * C_i + W_bg * bg  with W_i = m_i * prod_{j>i}(1-m_j).
"""
from __future__ import annotations

import time

import numpy as np


# ---------------------------------------------------------------- helpers
def _hex2rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def _rgb2hex(c) -> str:
    c = np.clip(np.round(np.asarray(c, float)), 0, 255).astype(int)
    return "#%02x%02x%02x" % tuple(c)


def rasterize_path(d: str, width: int, height: int, fill_rule: str = "evenodd",
                   clip_d: str | None = None) -> np.ndarray:
    """Antialiased coverage of a path (float32 [0,1], HxW) via resvg."""
    import cv2
    import resvg_py
    defs = f'<defs><clipPath id="c"><path d="{clip_d}"/></clipPath></defs>' if clip_d else ""
    clip = ' clip-path="url(#c)"' if clip_d else ""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">{defs}<path d="{d}" fill="#fff" '
           f'fill-rule="{fill_rule}"{clip}/></svg>')
    png = resvg_py.svg_to_bytes(svg_string=svg, width=width, height=height)
    im = cv2.imdecode(np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_UNCHANGED)
    return (im[..., 3].astype(np.float32) / 255.0)


def _stops_arrays(stops):
    off = np.array([float(s[0]) for s in stops], np.float32)
    col = np.stack([_hex2rgb(s[1]) for s in stops]).astype(np.float32)
    return off, col


def _field_np(fit: dict, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Colour field (0..255 float) of a fit at pixel centres (xs, ys 2D grids)."""
    t = fit["type"]
    if t == "flat":
        return np.broadcast_to(_hex2rgb(fit["color"]), xs.shape + (3,)).copy()
    if t == "linear":
        dx, dy = fit["x2"] - fit["x1"], fit["y2"] - fit["y1"]
        den = dx * dx + dy * dy
        tt = ((xs - fit["x1"]) * dx + (ys - fit["y1"]) * dy) / den if den > 1e-12 else np.zeros_like(xs)
    else:
        tt = np.hypot(xs - fit["cx"], ys - fit["cy"]) / max(fit["r"], 1e-6)
    tt = np.clip(tt, 0, 1)
    off, col = _stops_arrays(fit["stops"])
    return np.stack([np.interp(tt, off, col[:, k]) for k in range(3)], -1)


def _weights(masks, background_present=True):
    """W_i = m_i * prod_{j>i}(1-m_j) and trailing transmittance (for background)."""
    n = len(masks)
    W = [None] * n
    trans = np.ones_like(masks[0], dtype=np.float32)
    for i in range(n - 1, -1, -1):
        m = masks[i].astype(np.float32)
        W[i] = m * trans
        trans = trans * (1 - m)
    return W, trans


def _gauss_np(a, sigma):
    import cv2
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def render_fills(masks, fits, shape, background=None, blur_sigma: float = 0.0,
                 blur_from: int = 0) -> np.ndarray:
    """Numpy reference renderer. shape=(H,W[,3]). Returns uint8 HxWx3.
    Layers >= blur_from are composited as a group and blurred by blur_sigma."""
    H, W_ = shape[:2]
    ys, xs = np.mgrid[0:H, 0:W_].astype(np.float32) + 0.5
    bg = np.zeros((H, W_, 3), np.float32) if background is None else \
        np.broadcast_to(np.asarray(background, np.float32), (H, W_, 3))
    def comp(idx, base):
        out = base.astype(np.float32).copy()
        for i in idx:
            m = masks[i][..., None].astype(np.float32)
            out = _field_np(fits[i], xs, ys) * m + out * (1 - m)
        return out
    n = len(masks)
    if blur_sigma > 0 and blur_from < n:
        out = comp(range(0, blur_from), bg)
        P = np.zeros((H, W_, 3), np.float32); A = np.zeros((H, W_), np.float32)
        for i in range(blur_from, n):
            m = masks[i].astype(np.float32)
            P = _field_np(fits[i], xs, ys) * m[..., None] + P * (1 - m[..., None])
            A = m + A * (1 - m)
        P = _gauss_np(P, blur_sigma); A = _gauss_np(A, blur_sigma)
        out = P + (1 - A)[..., None] * out
    else:
        out = comp(range(n), bg)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- init
def _to_param_fit(fit: dict, n_stops: int) -> dict:
    """Resample any fit to uniform-stop linear/radial dict (colours float 0..255)."""
    u = np.linspace(0, 1, n_stops, dtype=np.float32)
    t = fit["type"]
    if t == "flat":
        col = np.tile(_hex2rgb(fit["color"]), (n_stops, 1))
        return {"type": "linear", "x1": 0., "y1": 0., "x2": 1., "y2": 0., "col": col, "flat": True}
    off, c0 = _stops_arrays(fit["stops"])
    col = np.stack([np.interp(u, off, c0[:, k]) for k in range(3)], -1)
    if t == "linear":
        return {"type": "linear", "x1": fit["x1"], "y1": fit["y1"], "x2": fit["x2"], "y2": fit["y2"], "col": col}
    return {"type": "radial", "cx": fit["cx"], "cy": fit["cy"], "r": fit["r"], "col": col}


def optimize_fills(target_rgb, masks, init_fits, background=None, weight=None, iters=400,
                   lr=0.5, n_stops=3, smooth_reg=0.05, crop=None, blur_sigma=0.0,
                   device="cpu", blur_from=0, color_lr=0.004, min_len=4.0, verbose=True):
    """Optimise all gradient fills jointly. Returns list of fit dicts (gradient.py format).

    lr: pixel-space learning rate for endpoints/centres (colours use color_lr, in 0..1 units).
    smooth_reg: weight on squared consecutive-stop differences (colours in 0..1).
    blur_sigma/blur_from: layers >= blur_from are composited as a group, then blurred.
    """
    import torch
    t0 = time.time()
    H, W_ = target_rgb.shape[:2]
    x0, y0, x1, y1 = crop if crop is not None else (0, 0, W_, H)
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W_, int(x1)), min(H, int(y1))
    pad = int(np.ceil(blur_sigma * 3)) if blur_sigma > 0 else 0
    # working window includes padding for blur; loss only on crop
    wx0, wy0, wx1, wy1 = max(0, x0 - pad), max(0, y0 - pad), min(W_, x1 + pad), min(H, y1 + pad)
    h, w = wy1 - wy0, wx1 - wx0
    sl_ = (slice(wy0, wy1), slice(wx0, wx1))
    n = len(masks)
    cm = [m[sl_].astype(np.float32) for m in masks]
    tgt = torch.tensor(target_rgb[sl_].astype(np.float32) / 255.0, device=device)
    lw = np.zeros((h, w), np.float32)
    lw[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = 1.0
    if weight is not None:
        lw = lw * weight[sl_].astype(np.float32)
    lw_t = torch.tensor(lw, device=device)[..., None]
    wsum = lw_t.sum().clamp(min=1.0)
    bg = torch.zeros((h, w, 3), device=device) if background is None else \
        torch.tensor(np.broadcast_to(np.asarray(background, np.float32) / 255.0, (h, w, 3)).copy(), device=device)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx += wx0 + 0.5; yy += wy0 + 0.5

    use_blur = blur_sigma > 0 and blur_from < n
    k_outer = list(range(0, blur_from)) if use_blur else list(range(n))
    k_inner = list(range(blur_from, n)) if use_blur else []
    # fixed compositing weights
    def wts(idx):
        res, trans = {}, np.ones((h, w), np.float32)
        for i in reversed(idx):
            res[i] = cm[i] * trans; trans = trans * (1 - cm[i])
        return res, trans
    Wo, To = wts(k_outer)
    Wi, Ti = wts(k_inner)
    ALPHA_IN = 1 - Ti if use_blur else None
    # per-layer bbox (mask support) and cached tensors
    pf = [_to_param_fit(f, n_stops) for f in init_fits]
    layers = [None] * n
    def build(idxs):
        ii, xs_, ys_, ls, ws = [], [], [], [], []
        for i in idxs:
            m = cm[i] > 0
            if not m.any():
                continue
            idx = np.flatnonzero(m.ravel())
            wi = (Wi if (use_blur and i >= blur_from) else Wo)[i]
            ii.append(idx); xs_.append(xx.ravel()[idx]); ys_.append(yy.ravel()[idx])
            ls.append(np.full(len(idx), i)); ws.append(wi.ravel()[idx])
        if not ii:
            return None
        T = lambda a, dt=None: torch.tensor(np.concatenate(a), device=device, dtype=dt)
        return dict(idx=T(ii), x=T(xs_, torch.float32), y=T(ys_, torch.float32), lid=T(ls),
                    w=T(ws, torch.float32)[:, None])
    groups = {"outer": build(k_outer), "inner": build(k_inner) if use_blur else None}
    geoT = torch.tensor([[p.get("x1", p.get("cx")), p.get("y1", p.get("cy")), p.get("x2", p.get("r")),
                          p.get("y2", 0.0)] for p in pf], dtype=torch.float32, device=device, requires_grad=True)
    colT = torch.tensor(np.stack([p["col"] / 255.0 for p in pf]), dtype=torch.float32, device=device, requires_grad=True)
    kinds = [p["type"] for p in pf]
    flat = [p.get("flat", False) for p in pf]
    ns = n_stops
    jj = torch.arange(ns, dtype=torch.float32, device=device)

    is_lin = torch.tensor([k == "linear" for k in kinds], device=device)

    def field(G):
        g = geoT[G["lid"]]  # (N,4)
        lin = is_lin[G["lid"]]
        dx, dy = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
        den = (dx * dx + dy * dy).clamp(min=1e-6)
        t_lin = ((G["x"] - g[:, 0]) * dx + (G["y"] - g[:, 1]) * dy) / den
        t_rad = torch.sqrt((G["x"] - g[:, 0]) ** 2 + (G["y"] - g[:, 1]) ** 2 + 1e-9) / g[:, 2].clamp(min=1e-3)
        s = torch.where(lin, t_lin, t_rad).clamp(0, 1) * (ns - 1)
        basis = torch.relu(1 - (s.unsqueeze(-1) - jj).abs())  # tent basis (N, ns)
        C = colT.clamp(0, 1)[G["lid"]]            # (N, ns, 3)
        return (basis.unsqueeze(-1) * C).sum(1)

    def gblur(a):
        r = int(np.ceil(blur_sigma * 3))
        ax = torch.arange(-r, r + 1, dtype=torch.float32, device=device)
        k = torch.exp(-ax ** 2 / (2 * blur_sigma ** 2)); k = k / k.sum()
        a = a.permute(2, 0, 1)[None]
        c = a.shape[1]
        a = torch.nn.functional.conv2d(torch.nn.functional.pad(a, (r, r, 0, 0)), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
        a = torch.nn.functional.conv2d(torch.nn.functional.pad(a, (0, 0, r, r)), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
        return a[0].permute(1, 2, 0)

    def accumulate(key):
        G = groups[key]
        acc = torch.zeros((h * w, 3), device=device)
        if G is not None:
            acc = acc.index_add(0, G["idx"], G["w"] * field(G))
        return acc.view(h, w, 3)

    def render():
        out = bg * torch.tensor(To, device=device)[..., None] + accumulate("outer")
        if use_blur:
            P = accumulate("inner")
            A = torch.tensor(ALPHA_IN, device=device)[..., None]
            out = gblur(P) + (1 - gblur(A)) * out
        return out

    # opaque in-place writes into a fresh zero tensor are fine for autograd (add only)
    def current_fits():
        res = []
        geoNp = geoT.detach().cpu().numpy(); colNp = colT.detach().clamp(0, 1).cpu().numpy()
        for i in range(n):
            g = geoNp[i]; c = colNp[i] * 255
            stops = [(float(j) / (ns - 1), _rgb2hex(c[j])) for j in range(ns)]
            if kinds[i] == "linear":
                d = {"type": "linear", "x1": float(g[0]), "y1": float(g[1]), "x2": float(g[2]), "y2": float(g[3]), "stops": stops}
            else:
                d = {"type": "radial", "cx": float(g[0]), "cy": float(g[1]), "r": float(g[2]), "stops": stops}
            res.append(d)
        return res

    def region_rmse(fits):
        out = render_fills_window(fits)
        sq = ((out.astype(np.float32) - target_rgb[sl_].astype(np.float32)) ** 2)
        res = []
        for i in range(n):
            vis = (cm[i] > 0.5)
            ww = lw > 0
            sel = vis & ww
            res.append(float(np.sqrt(sq[sel].mean())) if sel.any() else 0.0)
        return res, float(np.sqrt((sq * lw[..., None]).sum() / (lw.sum() * 3 + 1e-9)))

    def render_fills_window(fits):
        full = [dict(f) for f in fits]
        # shift into window coordinates by rendering on window grid
        return _render_window(cm, full, (wy0, wx0, h, w), background, blur_sigma, blur_from)

    # "before" error: initial fits with their original offsets
    before_regions, before = region_rmse(init_fits)
    # error after conversion to uniform stops (before optimisation)
    if verbose:
        print(f"[optimize] before rmse (crop, weighted): {before:.3f}")

    movable = torch.tensor([[not f] * 4 for f in flat], device=device, dtype=torch.float32)
    lin_mask = torch.tensor([k == "linear" and not f for k, f in zip(kinds, flat)], device=device)
    opt = torch.optim.Adam([{"params": [geoT], "lr": lr}, {"params": [colT], "lr": color_lr}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=1e-6)
    for it in range(iters):
        opt.zero_grad()
        out = render()
        loss = (((out - tgt) ** 2) * lw_t).sum() / (wsum * 3)
        cc = colT.clamp(0, 1)
        reg = ((cc[:, 1:] - cc[:, :-1]) ** 2).sum()
        ln = torch.sqrt((geoT[:, 2] - geoT[:, 0]) ** 2 + (geoT[:, 3] - geoT[:, 1]) ** 2 + 1e-9)
        pen = (torch.relu(min_len - ln) ** 2 * lin_mask).sum()
        loss_t = loss + smooth_reg * reg / max(n, 1) + 1e-4 * pen
        loss_t.backward()
        geoT.grad = geoT.grad * movable
        opt.step(); sched.step()
        if verbose and (it % 100 == 0 or it == iters - 1):
            print(f"  it {it:4d} mse={loss.item() * 255 ** 2:.2f} (rmse {np.sqrt(loss.item()) * 255:.2f})")
    fits = current_fits()
    reg_rmse, after = region_rmse(fits)
    for f, r in zip(fits, reg_rmse):
        f["rmse"] = r
    # flat inputs stay valid gradients (all stops equal)
    if verbose:
        print(f"[optimize] after rmse (crop, weighted): {after:.3f}   ({time.time() - t0:.1f}s)")
    return fits


def _render_window(cm, fits, win, background, blur_sigma, blur_from):
    """Render fits (global coordinates) on window win=(y0,x0,h,w) with window masks cm."""
    wy0, wx0, h, w = win
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs += wx0 + 0.5; ys += wy0 + 0.5
    bg = np.zeros((h, w, 3), np.float32) if background is None else \
        np.broadcast_to(np.asarray(background, np.float32), (h, w, 3))
    n = len(cm)
    out = bg.copy()
    inner = blur_sigma > 0 and blur_from < n
    for i in range(blur_from if inner else n):
        m = cm[i][..., None]
        out = _field_np(fits[i], xs, ys) * m + out * (1 - m)
    if inner:
        P = np.zeros((h, w, 3), np.float32); A = np.zeros((h, w), np.float32)
        for i in range(blur_from, n):
            m = cm[i]
            P = _field_np(fits[i], xs, ys) * m[..., None] + P * (1 - m[..., None]); A = m + A * (1 - m)
        out = _gauss_np(P, blur_sigma) + (1 - _gauss_np(A, blur_sigma))[..., None] * out
    return np.clip(out, 0, 255)
