"""Small SVG document builder + helpers (crop viewBox, svgo)."""
from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape


def _f(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


class SvgDoc:
    """Minimal SVG writer with defs, gradients, clip paths, groups."""

    def __init__(self, width: float, height: float, viewbox: tuple | None = None):
        self.width, self.height = width, height
        self.viewbox = viewbox or (0, 0, width, height)
        self.defs: list[str] = []
        self.body: list[str] = []
        self._stack: list[str] = []

    def _emit(self, s: str) -> None:
        self.body.append("  " * len(self._stack) + s)

    @staticmethod
    def _stops(stops) -> str:
        return "".join(
            f'<stop offset="{_f(o)}" stop-color="{c}"' + (f' stop-opacity="{_f(a[0])}"' if (a := rest) else "") + "/>"
            for o, c, *rest in stops
        )

    def add_linear_gradient(self, id, x1, y1, x2, y2, stops, units="userSpaceOnUse") -> str:
        self.defs.append(
            f'<linearGradient id="{id}" x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" '
            f'gradientUnits="{units}">{self._stops(stops)}</linearGradient>')
        return f"url(#{id})"

    def add_radial_gradient(self, id, cx, cy, r, stops, fx=None, fy=None, units="userSpaceOnUse") -> str:
        foc = f' fx="{_f(fx)}" fy="{_f(fy)}"' if fx is not None else ""
        self.defs.append(
            f'<radialGradient id="{id}" cx="{_f(cx)}" cy="{_f(cy)}" r="{_f(r)}"{foc} '
            f'gradientUnits="{units}">{self._stops(stops)}</radialGradient>')
        return f"url(#{id})"

    def add_clip_path(self, id, d) -> str:
        self.defs.append(f'<clipPath id="{id}"><path d="{d}" clip-rule="evenodd"/></clipPath>')
        return f"url(#{id})"

    def _attrs(self, fill, clip, opacity, id) -> str:
        a = f' fill="{fill}"'
        if id: a += f' id="{id}"'
        if clip: a += f' clip-path="{clip}"'
        if opacity is not None: a += f' opacity="{_f(opacity)}"'
        return a

    def add_path(self, d, fill, fill_rule="evenodd", clip=None, opacity=None, group=None, id=None) -> None:
        p = f'<path d="{d}"{self._attrs(fill, clip, opacity, id)} fill-rule="{fill_rule}"/>'
        if group:
            self._emit(f'<g id="{group}">'); self._stack.append(group)
            self._emit(p)
            self._stack.pop(); self._emit("</g>")
        else:
            self._emit(p)

    def add_rect(self, x, y, w, h, fill, clip=None, opacity=None, id=None) -> None:
        self._emit(f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}"'
                   f'{self._attrs(fill, clip, opacity, id)}/>')

    @contextlib.contextmanager
    def group(self, id=None, clip=None, opacity=None):
        a = (f' id="{id}"' if id else "") + (f' clip-path="{clip}"' if clip else "") + \
            (f' opacity="{_f(opacity)}"' if opacity is not None else "")
        self._emit(f"<g{a}>"); self._stack.append("g")
        try:
            yield self
        finally:
            self._stack.pop(); self._emit("</g>")

    def to_string(self, pretty: bool = True) -> str:
        vb = " ".join(_f(v) for v in self.viewbox)
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(self.width)}" '
                 f'height="{_f(self.height)}" viewBox="{vb}">']
        if self.defs:
            parts += ["<defs>"] + ["  " + d for d in self.defs] + ["</defs>"]
        parts += self.body + ["</svg>"]
        return ("\n" if pretty else "").join(parts) + ("\n" if pretty else "")

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.to_string(), encoding="utf-8")


def fill_from_fit(doc: SvgDoc, fit: dict, id: str) -> str:
    """Convert a gradient.py fit dict into a paint string (registering gradient in doc)."""
    t = fit["type"]
    if t == "flat":
        return fit["color"]
    if t == "linear":
        return doc.add_linear_gradient(id, fit["x1"], fit["y1"], fit["x2"], fit["y2"], fit["stops"])
    return doc.add_radial_gradient(id, fit["cx"], fit["cy"], fit["r"], fit["stops"])


def crop_viewbox(svg_text: str, bbox, pad: float = 0) -> str:
    """Set viewBox to bbox=(x0,y0,x1,y1) (+pad); width/height = viewBox size."""
    x0, y0, x1, y1 = bbox
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    w, h = x1 - x0, y1 - y0
    m = re.search(r"<svg\b[^>]*>", svg_text)
    tag = m.group(0)
    tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", tag)
    tag = tag[:-1] + f' width="{_f(w)}" height="{_f(h)}" viewBox="{_f(x0)} {_f(y0)} {_f(w)} {_f(h)}">'
    return svg_text[:m.start()] + tag + svg_text[m.end():]


_SVGO_CFG = """export default {
  multipass: true,
  plugins: [
    { name: 'preset-default', params: { overrides: {
      removeViewBox: false,
      mergePaths: false,
      cleanupIds: false,
      collapseGroups: false,
      convertShapeToPath: false,
      removeUselessDefs: false
    } } }
  ]
};
"""


def optimize_svgo(in_path, out_path, precision: int = 2) -> bool:
    """Run svgo (npx) keeping viewBox/ids/unmerged paths. Copies input on failure. Returns True if svgo succeeded."""
    in_path, out_path = Path(in_path), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td) / "svgo.config.mjs"
            cfg.write_text(_SVGO_CFG)
            tmp_out = Path(td) / "out.svg"
            cmd = ["npx.cmd" if shutil.which("npx.cmd") else "npx", "--yes", "svgo", "--config", str(cfg),
                   "-p", str(precision), "-i", str(in_path.resolve()), "-o", str(tmp_out)]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if r.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
                raise RuntimeError(r.stderr)
            shutil.copyfile(tmp_out, out_path)
            return True
    except Exception as e:  # noqa: BLE001
        print(f"[svgo] failed ({str(e)[:200]}), copying input")
        if in_path.resolve() != out_path.resolve():
            shutil.copyfile(in_path, out_path)
        return False
