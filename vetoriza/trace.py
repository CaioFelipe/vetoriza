"""Tracing: bitmap/alpha -> SVG path data (official potrace binary; potracer as optional fallback)."""
from __future__ import annotations

import os
import re
import subprocess

import cv2
import numpy as np

try:  # pure-python fallback; optional if the potrace binary is available
    import potrace
except ImportError:  # pragma: no cover
    potrace = None

# "auto" -> official potrace CLI if found (tools/potrace or $POTRACE_EXE or PATH), else potracer.
# Other values: "potrace" (CLI, error if missing), "potracer" (pure python).
BACKEND = "auto"

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EXE_CACHE: list = []


def potrace_exe() -> str | None:
    """Locate the official potrace binary (cached)."""
    if _EXE_CACHE:
        return _EXE_CACHE[0]
    import glob
    import shutil
    cands = [os.environ.get("POTRACE_EXE", "")]
    cands += glob.glob(os.path.join(_ROOT, "tools", "potrace", "**", "potrace.exe"), recursive=True)
    cands += glob.glob(os.path.join(_ROOT, "tools", "potrace", "**", "potrace"), recursive=True)
    home = os.path.join(os.path.expanduser("~"), ".vetoriza", "potrace")  # vetoriza-setup
    cands += glob.glob(os.path.join(home, "**", "potrace.exe"), recursive=True)
    cands += glob.glob(os.path.join(home, "**", "potrace"), recursive=True)
    cands.append(shutil.which("potrace") or "")
    exe = next((c for c in cands if c and os.path.isfile(c)), None)
    if exe:
        _EXE_CACHE.append(exe)
    return exe


def ensure_potrace() -> str | None:
    """Binário do potrace; se faltar, baixa uma vez (vetoriza-setup). None se não der."""
    exe = potrace_exe()
    if exe or os.environ.get("VETORIZA_NO_DOWNLOAD"):
        return exe
    import sys
    try:
        from .setup_potrace import download
        print("potrace não encontrado: baixando o binário oficial (uma vez)...", file=sys.stderr)
        download()
    except (Exception, SystemExit) as e:  # sem rede / plataforma sem binário
        print(f"falha ao baixar o potrace: {e}", file=sys.stderr)
    return potrace_exe()


def _f(v: float) -> str:
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def trace_mask(mask: np.ndarray, scale: float = 1.0, offset: tuple[float, float] = (0, 0),
               turdsize: int = 2, alphamax: float = 1.0, opttolerance: float = 0.2,
               backend: str | None = None) -> str:
    """Trace a boolean mask (True=filled) into an SVG path `d` (absolute coords).

    Coordinates are divided by `scale` then shifted by `offset` (x, y), so an
    upscaled mask yields original-space coordinates. Use fill-rule evenodd.
    backend: None -> module BACKEND; "auto" | "potrace" (CLI) | "potracer" (pure python).
    """
    backend = backend or BACKEND
    if backend in ("auto", "potrace"):
        exe = ensure_potrace()
        if exe:
            try:
                return _trace_mask_cli(exe, mask, scale, offset, turdsize, alphamax, opttolerance)
            except Exception:
                if backend == "potrace":
                    raise
        elif backend == "potrace":
            raise RuntimeError("potrace binary not found (tools/potrace, $POTRACE_EXE or PATH)")
    if potrace is None:
        raise RuntimeError("potrace binary not found and could not be downloaded. Run "
                           "`vetoriza-setup`, install potrace (apt/brew) or set $POTRACE_EXE; "
                           "or install the pure-Python fallback: pip install 'vetoriza[pure-python]'")
    bm = potrace.Bitmap(np.ascontiguousarray(~mask.astype(bool)))  # potracer inverts: pass ~mask
    plist = bm.trace(turdsize=turdsize, turnpolicy=potrace.POTRACE_TURNPOLICY_MINORITY,
                     alphamax=alphamax, opticurve=True, opttolerance=opttolerance)
    ox, oy = offset

    def P(p) -> str:
        return f"{_f(p.x / scale + ox)} {_f(p.y / scale + oy)}"

    parts: list[str] = []
    for curve in plist:
        sp = curve.start_point
        parts.append(f"M{P(sp)}")
        for seg in curve.segments:
            if seg.is_corner:
                parts.append(f"L{P(seg.c)}L{P(seg.end_point)}")
            else:
                parts.append(f"C{P(seg.c1)} {P(seg.c2)} {P(seg.end_point)}")
        parts.append("Z")
    return "".join(parts)


_TOK = re.compile(r"[MmLlCcZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _trace_mask_cli(exe, mask, scale, offset, turdsize, alphamax, opttolerance) -> str:
    m = np.asarray(mask, bool)
    h, w = m.shape
    pbm = b"P4 %d %d " % (w, h) + np.packbits(m, axis=1).tobytes()  # 1 = black = filled (single whitespace before raster)
    unit = 100
    cmd = [exe, "-s", "-r", "72", "-u", str(unit), "-t", str(turdsize), "-a", repr(float(alphamax)),
           "-O", repr(float(opttolerance)), "-z", "minority", "--flat", "-o", "-"]
    r = subprocess.run(cmd, input=pbm, capture_output=True, check=True)
    svg = r.stdout.decode("utf-8", "replace")
    tm = re.search(r"translate\(([-\d.eE+]+),([-\d.eE+]+)\)\s*scale\(([-\d.eE+]+),([-\d.eE+]+)\)", svg)
    dm = re.search(r'[\s<]d="([^"]*)"', svg)
    if not tm or not dm:
        if "<path" not in svg:
            return ""  # empty mask
        raise RuntimeError("unparseable potrace svg")
    tx, ty, sx, sy = (float(v) for v in tm.groups())  # pt == px at 72 dpi
    ox, oy = offset

    def P(x, y) -> str:
        return f"{_f((tx + x * sx) / scale + ox)} {_f((ty + y * sy) / scale + oy)}"

    toks = _TOK.findall(dm.group(1))
    out: list[str] = []
    i, cmdc, cx, cy, sx0, sy0 = 0, "", 0.0, 0.0, 0.0, 0.0
    n = len(toks)
    while i < n:
        t = toks[i]
        if t.isalpha():
            cmdc = t
            i += 1
            if cmdc in "zZ":
                out.append("Z")
                cx, cy = sx0, sy0
                continue
        rel = cmdc.islower()
        c = cmdc.upper()
        k = {"M": 2, "L": 2, "C": 6}[c]
        v = [float(x) for x in toks[i:i + k]]
        i += k
        if c == "C":
            pts = [(cx + v[j], cy + v[j + 1]) if rel else (v[j], v[j + 1]) for j in (0, 2, 4)]
            out.append("C" + " ".join(P(*p) for p in pts))
            cx, cy = pts[2]
        else:
            x, y = (cx + v[0], cy + v[1]) if rel else (v[0], v[1])
            out.append(("M" if c == "M" else "L") + P(x, y))
            cx, cy = x, y
            if c == "M":
                sx0, sy0 = x, y
                cmdc = "l" if rel else "L"  # implicit lineto after moveto
    return "".join(out)


def trace_soft_alpha(alpha: np.ndarray, threshold: float = 0.5, upsample: int = 4,
                     offset: tuple[float, float] = (0, 0), smooth: float = 0.0, **kw) -> str:
    """Bicubic-upsample soft alpha, threshold, trace; coords in source pixel space.

    Pixel centres are at integer+0.5 in SVG space; upsampling with cv2.resize
    aligns pixel edges, so no extra shift is needed.
    """
    a = alpha.astype(np.float32)
    if upsample > 1:
        h, w = a.shape
        a = cv2.resize(a, (w * upsample, h * upsample), interpolation=cv2.INTER_CUBIC)
    if smooth > 0:  # sigma em pixels da imagem ORIGINAL: remove degraus/ruído JPEG da borda
        a = cv2.GaussianBlur(a, (0, 0), smooth * max(upsample, 1))
    # pad so shapes touching the border close properly
    pad = 2
    m = np.pad(a >= threshold, pad)
    off = (offset[0] - pad / upsample, offset[1] - pad / upsample)
    return trace_mask(m, scale=upsample, offset=off, **kw)


def trace_color_vtracer(img_rgba: np.ndarray, **params) -> str:
    """Run vtracer on an HxWx4 uint8 RGBA array; return SVG text.

    Defaults: hierarchical stacked, mode spline (vtracer 1.0 Config API; Config attrs set via setattr). Extra params
    (filter_speckle, color_precision, layer_difference, corner_threshold,
    length_threshold, max_iterations, splice_threshold, path_precision) pass through.
    """
    import vtracer
    arr = np.ascontiguousarray(img_rgba, dtype=np.uint8)
    if arr.shape[2] == 3:
        arr = np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
    h, w = arr.shape[:2]
    cfg = vtracer.Config()
    cfg.hierarchical = "stacked"
    cfg.mode = "spline"
    for k, v in params.items():
        setattr(cfg, k, v)
    return vtracer.convert_pixels(arr.tobytes(), w, h, cfg)


def paths_from_svg(svg_text: str) -> list[dict]:
    """Extract <path> elements as dicts(d, fill, transform) in document order."""
    out = []
    for m in re.finditer(r"<path\b([^>]*)>", svg_text, re.S):
        attrs = dict(re.findall(r'([\w:-]+)\s*=\s*"([^"]*)"', m.group(1)))
        out.append({"d": attrs.get("d", ""), "fill": attrs.get("fill", ""),
                    "transform": attrs.get("transform", "")})
    return out
