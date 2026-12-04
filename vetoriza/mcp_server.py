"""Servidor MCP do vetoriza: expõe o pipeline para qualquer agente de IA compatível com MCP
(Claude Code, Cursor, Codex, Gemini CLI, Windsurf, ...).

    vetoriza-mcp            # stdio (padrão)
    python -m vetoriza.mcp_server

O guia de uso (AGENT_GUIDE.md) vai nas `instructions` do servidor e no recurso
`vetoriza://guide`, então o agente recebe as regras sem precisar ler nenhum arquivo do repo.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

try:  # SDK MCP 2.x
    from mcp.server.mcpserver import Image, MCPServer as _Server
except ImportError:  # SDK MCP 1.x
    from mcp.server.fastmcp import FastMCP as _Server, Image  # type: ignore

GUIDE = (Path(__file__).with_name("AGENT_GUIDE.md")).read_text(encoding="utf-8")

mcp = _Server("vetoriza", instructions=GUIDE)

_PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
            (70, 240, 240), (240, 50, 230), (128, 128, 0), (0, 128, 128), (170, 110, 40)]


# ---------------------------------------------------------------- helpers
@contextlib.contextmanager
def _quiet():
    """stdout é o canal do protocolo MCP (stdio): todo print do pipeline vai p/ stderr."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _png(rgb: np.ndarray, max_side: int = 1400) -> Image:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return Image(data=buf.tobytes(), format="png")


def _check_image(path: str) -> Path:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"image not found: {p}")
    return p


def _to_canvas(svg_text: str, W: int, H: int) -> str:
    """SVGs exportados têm viewBox recortado, mas as coordenadas são do espaço da imagem
    original: basta trocar o <svg> raiz para o canvas inteiro para sobrepor ao original."""
    m = re.search(r"<svg\b[^>]*>", svg_text)
    tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", m.group(0))
    tag = tag[:-1] + f' width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
    return svg_text[:m.start()] + tag + svg_text[m.end():]


def _render_over(svg_path: str | Path, img: np.ndarray, base: np.ndarray) -> np.ndarray:
    from . import compare
    H, W = img.shape[:2]
    txt = _to_canvas(Path(svg_path).read_text(encoding="utf-8"), W, H)
    return compare.render_svg(txt, W, H, background=base)


def _side_by_side(a: np.ndarray, b: np.ndarray, sep: int = 8) -> np.ndarray:
    bar = np.full((a.shape[0], sep, 3), 128, np.uint8)
    return np.hstack([a, bar, b])


def _potrace_note() -> str | None:
    from .trace import potrace_exe
    if potrace_exe():
        return None
    return ("potrace binary not found yet: vectorize_logo downloads the official binary on first "
            "use (needs internet). Offline: apt/brew install potrace or set $POTRACE_EXE.")


# ---------------------------------------------------------------- tools
@mcp.tool()
def analyze_logo(image_path: str, gap: int = 0) -> list:
    """Fast analysis of a raster logo image BEFORE vectorizing (a few seconds).

    Detects the separate parts (numbered), the background, the strategy that will be used
    for each part (gradient / palette / banded) and the suggested grouping of parts into
    logos (one SVG per logo). Returns JSON plus an annotated image: each part has a numbered
    box, colored by logo group. Use it to decide `groups` / `part_modes` for vectorize_logo.

    Args:
        image_path: absolute path to a PNG/JPG/WebP image.
        gap: max distance in px to join pieces into one part (0 = auto, ~1% of image size).
    """
    from .cli import analyze
    p = _check_image(image_path)
    with _quiet():
        ctx = analyze(str(p), gap=gap or None, verbose=False)
    img = ctx["img"].copy()
    group_of = {i: g for g, grp in enumerate(ctx["groups"]) for i in grp}
    t = max(2, round(max(img.shape[:2]) / 400))
    for e in ctx["elements"]:
        x0, y0, x1, y1 = e["bbox"]
        c = _PALETTE[group_of.get(e["index"], 0) % len(_PALETTE)]
        cv2.rectangle(img, (x0, y0), (x1, y1), c, t)
        cv2.putText(img, str(e["index"]), (x0 + 2, max(y0 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * t, c, t, cv2.LINE_AA)
    info = {
        "image": str(p), "size": [int(ctx["img"].shape[1]), int(ctx["img"].shape[0])],
        "background": ctx["background"], "background_uniform": ctx["background_uniform"],
        "gap": ctx["gap"], "parts": ctx["elements"],
        "suggested_groups": ctx["groups"],
        "groups_param": ";".join(",".join(map(str, g)) for g in ctx["groups"]),
        "note": "Boxes in the image are colored by suggested logo group. Pass `groups` to "
                "vectorize_logo to change it (format: parts of a logo joined by ',', logos by ';').",
    }
    if (n := _potrace_note()):
        info["warning"] = n
    return [json.dumps(info, indent=1), _png(img)]


@mcp.tool()
def vectorize_logo(image_path: str, output_dir: str = "", groups: str = "", mode: str = "auto",
                   part_modes: str = "", soften: float = 3.0, keep_background: bool = False,
                   gap: int = 0, name: str = "") -> list:
    """Vectorize a raster logo into SVG file(s). Takes 20 s to 5 min depending on complexity.

    Writes one SVG per logo (transparent background, tight viewBox) and returns JSON with the
    files, the strategy per part, quality metrics (iou, de_mean = ΔE2000 color error) and
    warnings, plus a side-by-side image (original | vector) to verify visually.

    Args:
        image_path: absolute path to a PNG/JPG/WebP image.
        output_dir: where to write (default: <image folder>/<image name>_vetoriza/).
        groups: which parts form each logo, e.g. "0;1,2" (see analyze_logo). Empty = automatic.
        mode: force one strategy for all parts: auto | gradient | palette | banded.
        part_modes: per-part override, e.g. "0:palette,2:banded".
        soften: interior blur for banded parts (2 = sharper, 4 = smoother seams).
        keep_background: also vectorize the background (as a fitted flat/gradient rectangle).
        gap: max px distance to join pieces into one part (0 = auto).
        name: file name prefix (default: image name).
    """
    from . import preprocess
    from .cli import main
    p = _check_image(image_path)
    out = Path(output_dir).expanduser() if output_dir else p.parent / f"{p.stem}_vetoriza"
    argv = [str(p), "-o", str(out), "--mode", mode, "--soften", str(soften)]
    if groups:
        argv += ["--groups", groups]
    if part_modes:
        argv += ["--part-mode", part_modes]
    if keep_background:
        argv.append("--keep-bg")
    if gap:
        argv += ["--gap", str(int(gap))]
    if name:
        argv += ["--name", name]
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        summary = main(argv)

    img = preprocess.load_rgb(str(p))
    base = preprocess.estimate_background(img).astype(np.uint8)
    canvas = base.copy()
    warnings = []
    for f in summary["files"]:
        if "full_svg" not in f:
            continue
        canvas = _render_over(f["full_svg"], img, canvas)
        tag = Path(f["file"]).name
        if f.get("iou", 1) < 0.97:
            warnings.append(f"{tag}: iou {f['iou']:.3f} < 0.97 — shape differs; check edges/missing parts.")
        if f.get("de_mean", 0) > 5:
            warnings.append(f"{tag}: color error ΔE {f['de_mean']:.1f} > 5 — check colors/gradients.")
        if f.get("bytes", 0) > 200_000:
            warnings.append(f"{tag}: large file ({f['bytes'] // 1024} KB).")
    if any(e["mode"] == "banded" for e in summary["elements"]):
        warnings.append("Some parts use 'banded' (SVG blur filters): fine for screens/print, "
                        "not for cutting plotters or tools without filter support.")
    if (n := _potrace_note()):
        warnings.append(n)
    summary["warnings"] = warnings
    summary["output_dir"] = str(out)
    summary["next_step"] = ("Look at the comparison image, then call inspect_detail on thin "
                            "strokes, small text and color transitions before delivering.")
    return [json.dumps(summary, indent=1), _png(_side_by_side(img, canvas))]


@mcp.tool()
def inspect_detail(image_path: str, svg_path: str, x: int, y: int, width: int, height: int,
                   zoom: int = 4) -> list:
    """Zoomed side-by-side of one region: original | vector | difference heatmap.

    Use after vectorize_logo to check thin strokes, small text, edges and gradient seams —
    defects that metrics and the full-size preview don't show. Coordinates are in pixels of
    the ORIGINAL image (same space as the part bboxes from analyze_logo).

    Args:
        image_path: the original raster image.
        svg_path: an SVG produced by vectorize_logo (any of the output files).
        x, y, width, height: region in original-image pixels.
        zoom: magnification (default 4).
    """
    from . import compare, preprocess
    p = _check_image(image_path)
    img = preprocess.load_rgb(str(p))
    H, W = img.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, x0 + max(4, int(width))), min(H, y0 + max(4, int(height)))
    base = preprocess.estimate_background(img).astype(np.uint8)
    r = _render_over(svg_path, img, base)
    a, b = img[y0:y1, x0:x1], r[y0:y1, x0:x1]
    de = compare.delta_e(a, b)
    heat = cv2.applyColorMap(np.clip(de * 255 / 20, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    z = max(1, min(int(zoom), 1600 // max(1, x1 - x0)))
    big = lambda m: cv2.resize(m, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    sheet = np.hstack([big(a), np.full((a.shape[0] * z, 8, 3), 128, np.uint8), big(b),
                       np.full((a.shape[0] * z, 8, 3), 128, np.uint8), big(heat)])
    info = {"region": [x0, y0, x1, y1], "zoom": z, "de_mean": round(float(de.mean()), 2),
            "de_p95": round(float(np.percentile(de, 95)), 2),
            "legend": "left: original | middle: vector | right: ΔE heatmap (blue=match, red≥20)"}
    return [json.dumps(info), _png(sheet, max_side=2400)]


@mcp.resource("vetoriza://guide")
def guide() -> str:
    """How to use the vetoriza tools (workflow, strategies, parameters, quality criteria)."""
    return GUIDE


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
