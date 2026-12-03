"""Preprocessing: loading, background estimation, alpha matting, quantization."""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu


def load_rgb(path: str) -> np.ndarray:
    """Load an image as HxWx3 uint8 RGB (alpha composited on white)."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def _lab(img: np.ndarray) -> np.ndarray:
    """Convert float/uint8 RGB to float32 Lab (L 0-100)."""
    a = np.clip(img, 0, 255).astype(np.float32) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB)


def estimate_background(img: np.ndarray, method: str = "auto") -> np.ndarray:
    """Estimate a smooth background (float32 RGB) ignoring foreground.

    Iteratively: mask pixels far from the current fit (plus a dilation margin),
    then fit a low-order 2D polynomial per channel on the remaining pixels.
    method: "poly" (order-4 polynomial), "median" (large-kernel masked blur),
    or "auto" (poly, which handles radial gradients well).
    """
    h, w = img.shape[:2]
    f = img.astype(np.float32)
    if method in ("auto", "constant"):
        # fundo uniforme na borda (caso comum: logo sobre branco) -> cor constante.
        # O polinômio só é confiável quando o fundo envolve a imagem toda; se ele só
        # aparece numa moldura fina (ex.: ícone de app), extrapola e inventa "manchas".
        b = max(2, min(h, w) // 50)
        border = np.concatenate([f[:b].reshape(-1, 3), f[-b:].reshape(-1, 3),
                                 f[:, :b].reshape(-1, 3), f[:, -b:].reshape(-1, 3)])
        med = np.median(border, axis=0)
        de = np.linalg.norm(_lab(border[None]) [0] - _lab(med[None, None])[0, 0], axis=-1)
        if method == "constant" or np.percentile(de, 90) < 4.0:
            return np.broadcast_to(med.astype(np.float32), f.shape).copy()
    s = 4
    small = cv2.resize(f, (w // s, h // s), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    xn, yn = xx / sw * 2 - 1, yy / sh * 2 - 1

    def basis(x, y, order):
        return np.stack([x**i * y**j for i in range(order + 1)
                         for j in range(order + 1 - i)], axis=-1)

    if method == "median":
        k = max(15, (min(h, w) // 8) | 1)
        valid = np.ones((sh, sw), bool)
        # strong edges / outliers vs. heavy median
        med = cv2.medianBlur(small.astype(np.uint8), 5).astype(np.float32)
        ref = cv2.GaussianBlur(med, (0, 0), k / 3)
        d = np.abs(_lab(med) - _lab(ref))
        valid = np.linalg.norm(d, axis=-1) < 6
        valid = ~cv2.dilate((~valid).astype(np.uint8), np.ones((5, 5))).astype(bool)
        wgt = valid.astype(np.float32)[..., None]
        num = cv2.GaussianBlur(small * wgt, (0, 0), k / 3)
        den = cv2.GaussianBlur(wgt, (0, 0), k / 3)[..., None] if wgt.ndim == 2 else cv2.GaussianBlur(wgt[..., 0], (0, 0), k / 3)[..., None]
        bg_small = num / np.maximum(den, 1e-4)
    else:
        A = basis(xn, yn, 4).reshape(-1, 15)
        valid = np.ones(sh * sw, bool)
        bg_small = small.copy()
        for it in range(8):
            for c in range(3):
                y = small[..., c].reshape(-1)
                coef, *_ = np.linalg.lstsq(A[valid], y[valid], rcond=None)
                bg_small[..., c] = (A @ coef).reshape(sh, sw)
            dist = np.linalg.norm(_lab(small) - _lab(np.clip(bg_small, 0, 255)), axis=-1)
            dist = dist.reshape(-1)
            thr = max(3.0, 2.5 * np.median(dist[valid]) + 1.0)
            bad = (dist > thr).astype(np.uint8).reshape(sh, sw)
            bad = cv2.dilate(bad, np.ones((5, 5), np.uint8))
            valid = (bad == 0).reshape(-1)
            if valid.sum() < 0.2 * valid.size:
                break
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(bg, 0, 255).astype(np.float32)


def foreground_alpha(img: np.ndarray, bg: np.ndarray, low: float | None = None,
                     high: float | None = None) -> np.ndarray:
    """Soft alpha in [0,1] from Lab delta-E between image and background.

    alpha = clip((dE - low) / (high - low)). Defaults: low from the noise level
    of the (mostly background) distance map, high = Otsu threshold of dE
    (so alpha reaches 1 at the Otsu level, giving a ~0.5 edge near half-coverage
    for saturated foregrounds).
    """
    de = np.linalg.norm(_lab(img) - _lab(bg), axis=-1)
    if high is None or low is None:
        otsu = float(threshold_otsu(np.minimum(de, 100.0)))
        if low is None:
            bgpix = de[de < otsu]
            low = float(np.percentile(bgpix, 99)) if bgpix.size else 2.0
            low = float(np.clip(low, 1.0, otsu * 0.5))
        if high is None:
            high = max(low + 1.0, otsu * 1.0)
    alpha = np.clip((de - low) / (high - low), 0, 1).astype(np.float32)
    return fill_enclosed(alpha, de, low)


def fill_enclosed(alpha: np.ndarray, de: np.ndarray, low: float) -> np.ndarray:
    """Buracos FECHADOS da forma com cor diferente do fundo (creme dentro de um mascote sobre
    branco, cinza-claro dentro de um contorno) são frente, não fundo: o Otsu global os perde
    porque estão perto da cor do fundo. Buracos com a cor do fundo continuam transparentes."""
    from scipy import ndimage as ndi
    m = alpha > 0.5
    holes = ndi.binary_fill_holes(m) & ~m
    n, lab = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
    if n <= 1:
        return alpha
    thr = 6.0  # ΔE visível; não usar `low`, que é inflado pelos próprios pixels claros
    med = ndi.median(de, lab, index=np.arange(1, n))
    fill = np.zeros(n, bool)
    fill[1:] = np.asarray(med) > thr
    out = alpha.copy()
    out[fill[lab]] = 1.0
    return out


def upscale(img: np.ndarray, factor: int, models_dir: str = "models") -> np.ndarray:
    """Upscale by integer factor. Uses cv2.dnn_superres model in models/ if found
    (files named like EDSR_x4.pb, FSRCNN_x3.pb, ESPCN_x2.pb, LapSRN_x2.pb), else Lanczos."""
    if factor <= 1:
        return img.copy()
    try:
        for p in glob.glob(os.path.join(models_dir, f"*_x{factor}.pb")):
            name = os.path.basename(p).split("_")[0].lower()
            sr = cv2.dnn_superres.DnnSuperResImpl_create()
            sr.readModel(p)
            sr.setModel(name, factor)
            return sr.upsample(np.ascontiguousarray(img))
    except Exception:
        pass
    h, w = img.shape[:2]
    return cv2.resize(img, (w * factor, h * factor), interpolation=cv2.INTER_LANCZOS4)


def denoise(img: np.ndarray, strength: str = "medium") -> np.ndarray:
    """Edge-preserving denoise (fastNlMeans) for uint8 RGB; handles JPEG artifacts."""
    h = {"low": 3, "medium": 6, "high": 10}.get(strength, 6)
    bgr = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, h, h, 5, 15)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def unmix_foreground(img: np.ndarray, bg: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Estimate true foreground colour F=(I-(1-a)B)/a (clipped) where a>0.05.

    Elsewhere returns the image colour. Very low alpha is noisy, so the result
    is blended toward the image as alpha drops below 0.3.
    """
    I = img.astype(np.float32)
    a = alpha[..., None]
    F = (I - (1 - a) * bg) / np.maximum(a, 0.05)
    F = np.clip(F, 0, 255)
    t = np.clip((alpha - 0.05) / 0.25, 0, 1)[..., None]
    return (t * F + (1 - t) * I).astype(np.float32)


def quantize(img: np.ndarray, mask: np.ndarray, k: int, space: str = "lab",
             seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k-means colour quantization inside mask.

    Returns (labels HxW int32, -1 outside mask; palette kx3 uint8 RGB).
    """
    im8 = np.clip(img, 0, 255).astype(np.uint8)
    feat = cv2.cvtColor(im8, cv2.COLOR_RGB2LAB) if space == "lab" else im8
    pts = feat[mask].astype(np.float32)
    labels = np.full(mask.shape, -1, np.int32)
    if len(pts) == 0:
        return labels, np.zeros((0, 3), np.uint8)
    k = max(1, min(k, len(pts)))
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
    _, lab, _ = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(-1)
    labels[mask] = lab
    rgb = im8[mask].astype(np.float32)
    pal = np.zeros((k, 3), np.uint8)
    for i in range(k):
        sel = lab == i
        pal[i] = np.round(rgb[sel].mean(0)) if sel.any() else 0
    return labels, pal


def clean_labels(labels: np.ndarray, min_area: int, iterations: int = 1) -> np.ndarray:
    """Remove islands smaller than min_area by reassigning them to the dominant
    neighbouring label (-1 background is never assigned to foreground islands
    unless it is the only neighbour); then a 3x3 mode filter per iteration."""
    out = labels.copy()
    for _ in range(iterations):
        for l in np.unique(out):
            m = (out == l).astype(np.uint8)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    continue
                comp = cc == i
                ring = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~comp
                nb = out[ring]
                nb = nb[nb != l]
                if nb.size == 0:
                    continue
                fg = nb[nb >= 0]
                pick = fg if fg.size else nb
                out[comp] = np.bincount(pick - pick.min()).argmax() + pick.min()
    return out
