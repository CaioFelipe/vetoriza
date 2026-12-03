"""Comando genérico:  python -m vetoriza IMAGEM [-o pasta] [opções]

Detecta os elementos da imagem, classifica cada um e escolhe a estratégia:
  gradient  -> cor única ou gradiente simples (texto, wordmarks)
  palette   -> poucas cores chapadas (logos flat multicoloridos)
  banded    -> sombreado/3D (fitas, chanfros, brilhos): facetas nítidas + segmentos suaves
Exporta um SVG por elemento (fundo transparente, viewBox justo), um SVG com tudo,
e relatório (métricas + heatmaps) em <pasta>/report/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import compare, pipeline, preprocess, segment
from .gradient import fit_best
from .svgbuild import SvgDoc, crop_viewbox, optimize_svgo


def classify(fg, alpha, el_mask, flat_tol=7.0, palette_tol=7.0, max_k=12):
    """Retorna (modo, info). Ordem: gradiente simples < paleta chapada < sombreado."""
    core = pipeline._core(el_mask & (alpha > 0.9), 2)
    g = fit_best(fg, core, max_stops=3, tol=2.0)
    if g["rmse"] <= 3.5:  # 1 cor / 1 degradê explica com folga
        return "gradient", {"rmse": round(g["rmse"], 2), "fit": g["type"]}
    p = pipeline.palette_fit(fg, el_mask, max_k=max_k, tol=palette_tol)
    if p is not None and len(p[1]) == 1:
        return "gradient", {"rmse": round(p[2], 2), "fit": "flat"}
    if p is not None:  # poucas cores chapadas explicam melhor que um degradê "médio"
        return "palette", {"k": len(p[1]), "rmse": round(p[2], 2), "_p": p}
    if g["rmse"] <= flat_tol:
        return "gradient", {"rmse": round(g["rmse"], 2), "fit": g["type"]}
    return "banded", {"rmse_gradient": round(g["rmse"], 2)}


def parse_groups(spec: str | None, n: int) -> list[list[int]]:
    if not spec:
        return [[i] for i in range(n)]
    return [[int(x) for x in g.split(",") if x.strip()] for g in spec.split(";") if g.strip()]


def parse_part_modes(spec: str | None) -> dict[int, str]:
    out = {}
    for item in (spec or "").split(","):
        if ":" in item:
            i, m = item.split(":", 1)
            out[int(i)] = m.strip()
    return out


def analyze(image: str, gap: int | None = None, min_area: int = 50, mode: str = "auto",
            part_modes: dict[int, str] | None = None, verbose: bool = True) -> dict:
    """Fundo, alpha, partes (elementos), estratégia por parte e agrupamento automático em logos."""
    img = preprocess.load_rgb(image); H, W = img.shape[:2]
    bg = preprocess.estimate_background(img)
    alpha = preprocess.foreground_alpha(img, bg)
    fg = np.clip(preprocess.unmix_foreground(img, bg, alpha), 0, 255).astype(np.uint8)
    gap = gap or max(4, round(0.01 * max(H, W)))
    els = segment.find_elements(alpha > 0.5, gap=gap, min_area=min_area)
    if verbose:
        print(f"{len(els)} parte(s) (gap={gap}):")
    pad = 3
    per_el, elements = [], []
    for i, e in enumerate(els):
        x0, y0, x1, y1 = e["bbox"]
        bb = (max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad, H))
        m = np.zeros((H, W), bool); m[bb[1]:bb[3], bb[0]:bb[2]] = alpha[bb[1]:bb[3], bb[0]:bb[2]] > 0.5
        want = (part_modes or {}).get(i, mode)
        md, info = classify(fg, alpha, m) if want == "auto" else (want, {})
        if md == "palette" and "_p" not in info:
            p = pipeline.palette_fit(fg, m, max_k=12, tol=8.0, med_tol=3.0)
            if p is None:
                md = "banded"
            else:
                info["_p"] = p
        per_el.append((bb, m, md, info))
        pub = {k: v for k, v in info.items() if k != "_p"}
        if verbose:
            print(f"  [{i}] bbox={e['bbox']} modo={md} {pub}")
        elements.append({"index": i, "bbox": list(map(int, e["bbox"])), "area": int(e["area"]),
                         "mode": md, **pub})
    groups = segment.group_logos(els, (H, W))
    bgc = bg[0, 0] if np.allclose(bg, bg[0, 0]) else bg.reshape(-1, 3).mean(0)
    return {"img": img, "bg": bg, "alpha": alpha, "fg": fg, "els": els, "per_el": per_el,
            "elements": elements, "groups": groups, "gap": gap,
            "background": "#%02x%02x%02x" % tuple(int(v) for v in bgc),
            "background_uniform": bool(np.allclose(bg, bg[0, 0]))}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="vetoriza", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("-o", "--out", default="output")
    ap.add_argument("--name", help="prefixo dos arquivos (padrão: nome da imagem)")
    ap.add_argument("--gap", type=int, help="distância p/ agrupar pedaços num elemento (px). "
                    "Padrão: ~1%% do maior lado")
    ap.add_argument("--groups", help='define os logos manualmente (índices das partes), ex: "0;1,2". '
                    'Padrão: agrupamento automático pelo maior salto de distância')
    ap.add_argument("--mode", choices=["auto", "gradient", "palette", "banded"], default="auto",
                    help="força a estratégia para todos os elementos")
    ap.add_argument("--soften", type=float, default=3.0, help="desfoque interno (banded)")
    ap.add_argument("--keep-bg", action="store_true", help="inclui o fundo (gradiente ajustado)")
    ap.add_argument("--part-mode", help='estratégia por parte, ex: "0:palette,2:banded" (sobrepõe --mode)')
    ap.add_argument("--min-area", type=int, default=50)
    a = ap.parse_args(argv)

    t0 = time.time()
    out = Path(a.out); rep = out / "report"; rep.mkdir(parents=True, exist_ok=True)
    name = a.name or Path(a.image).stem
    ctx = analyze(a.image, gap=a.gap, min_area=a.min_area, mode=a.mode,
                  part_modes=parse_part_modes(a.part_mode))
    img, bg, alpha, fg = ctx["img"], ctx["bg"], ctx["alpha"], ctx["fg"]
    els, per_el = ctx["els"], ctx["per_el"]
    H, W = img.shape[:2]
    summary = {"image": a.image, "elements": ctx["elements"], "files": []}

    def draw(doc, i):
        bb, m, mode, info = per_el[i]
        gid = f"e{i}"
        if mode == "gradient":
            pipeline.add_flat_or_gradient(doc, fg, alpha, bb, gid, max_stops=3)
        elif mode == "palette":
            labels, pal, _ = info["_p"]
            pipeline.add_palette(doc, fg, alpha, bb, gid, labels, pal)
        else:
            pipeline.add_banded(doc, fg, alpha, bb, gid, soften=a.soften)

    bgfit = None
    if a.keep_bg:
        sm = ~(alpha > 0.05)
        bgfit = fit_best(img, sm, max_stops=3, tol=1.0)

    def new_doc():
        d = SvgDoc(W, H)
        if bgfit is not None:
            from .svgbuild import fill_from_fit
            d.add_rect(0, 0, W, H, fill_from_fit(d, bgfit, "bg"), id="background")
        return d

    groups = parse_groups(a.groups, len(els)) if a.groups else ctx["groups"]
    print(f"logos: {groups}" + ("" if a.groups else "  (auto; use --groups p/ mudar)"))
    summary["logos"] = groups
    full_doc = new_doc()
    for gi, grp in enumerate(groups):
        doc = new_doc()
        for i in grp:
            draw(doc, i)
        bbs = [per_el[i][0] for i in grp]
        bb = (min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs))
        fn = f"{name}_{gi}" if len(groups) > 1 else name
        svg_full = doc.to_string()
        (rep / f"{fn}_full.svg").write_text(svg_full, encoding="utf-8")
        mask = np.zeros((H, W), bool)
        for i in grp:
            mask |= per_el[i][1]
        r = compare.report(img, rep / f"{fn}_full.svg", bg=bg.astype(np.uint8), mask=mask,
                           crop=bb, out_prefix=str(rep / fn), scale=2)
        raw = rep / f"{fn}_raw.svg"
        raw.write_text(svg_full if a.keep_bg and len(groups) == 1 else crop_viewbox(svg_full, bb),
                       encoding="utf-8")
        optimize_svgo(raw, out / f"{fn}.svg")
        size = (out / f"{fn}.svg").stat().st_size
        print(f"  -> {out / (fn + '.svg')}  {size / 1024:.1f} KB  "
              f"dE={r['de_mean']:.2f} p95={r['de_p95']:.1f} IoU={r.get('iou', 0):.3f}")
        summary["files"].append({"file": str(out / f"{fn}.svg"), "full_svg": str(rep / f"{fn}_full.svg"),
                                 "heatmap": str(rep / f"{fn}_heatmap.png"),
                                 "bbox": [int(v) for v in bb], "elements": grp, "bytes": size,
                                 **{k: round(v, 4) for k, v in r.items()}})
    if len(groups) > 1:
        for i in range(len(els)):
            draw(full_doc, i)
        full_doc.save(rep / f"{name}_all_raw.svg")
        optimize_svgo(rep / f"{name}_all_raw.svg", out / f"{name}_all.svg")
        summary["files"].append({"file": str(out / f"{name}_all.svg"), "elements": list(range(len(els)))})
    summary["seconds"] = round(time.time() - t0, 1)
    (rep / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"pronto em {summary['seconds']}s — relatório: {rep}")
    return summary


if __name__ == "__main__":
    main()
