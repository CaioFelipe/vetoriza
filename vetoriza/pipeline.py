"""Estratégias de alto nível: combina preprocess/trace/gradient/svgbuild por elemento."""
from __future__ import annotations

import cv2
import numpy as np

from .gradient import fit_best
from .preprocess import clean_labels, quantize
from .svgbuild import SvgDoc, fill_from_fit
from .trace import trace_soft_alpha

EDGE_SMOOTH = 0.65   # sigma (px originais) aplicado ao alpha antes do limiar
REGION_SMOOTH = 1.6  # idem para máscaras de regiões internas


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    er = cv2.erode(mask.astype(np.uint8), k).astype(bool)
    return er if er.sum() > 20 else mask


def _fit(fg, mask, max_stops, tol, erode=1):
    return fit_best(fg, _erode(mask, erode), max_stops=max_stops, tol=tol)


def add_flat_or_gradient(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str,
                         upsample: int = 6, max_stops: int = 3, tol: float = 3.0,
                         threshold: float = 0.5, opttolerance: float = 0.35) -> dict:
    """Elemento de cor única ou gradiente simples: contorno pelo alpha + 1 preenchimento ajustado."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    d = trace_soft_alpha(a, threshold, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                         opttolerance=opttolerance, alphamax=1.0)
    mask = np.zeros(alpha.shape, bool)
    mask[y0:y1, x0:x1] = a > 0.5
    fit = _fit(fg, mask, max_stops, tol, erode=2)
    doc.add_path(d, fill_from_fit(doc, fit, gid), id=gid + "-shape")
    return fit


def segment_by_edges(fg: np.ndarray, mask: np.ndarray, n_segments: int = 600,
                     compactness: float = 8.0, merge_thresh: float = 0.08) -> np.ndarray:
    """Superpixels SLIC (Lab) + fusão hierárquica por força de aresta.

    As fronteiras resultantes caem sobre arestas reais (chanfros, dobras da fita), não em
    faixas arbitrárias de um gradiente suave. Retorna labels (-1 fora da máscara).
    """
    from skimage import color, filters, graph, segmentation
    lab = color.rgb2lab(fg)
    sp = segmentation.slic(lab, n_segments=n_segments, compactness=compactness, mask=mask,
                           convert2lab=False, start_label=1, enforce_connectivity=True)
    # aresta = gradiente de luminância + croma, normalizado
    e = sum(filters.sobel(cv2.GaussianBlur(lab[..., c], (0, 0), 1.0)) * w
            for c, w in ((0, 1.0), (1, 0.7), (2, 0.7)))
    e = e / (np.percentile(e[mask], 99) + 1e-6)
    rag = graph.rag_boundary(sp, e.astype(np.float64))

    def weight(g, src, dst, n):
        default = {"weight": 0.0, "count": 0}
        c1 = g[src].get(n, default)["count"]; c2 = g[dst].get(n, default)["count"]
        w1 = g[src].get(n, default)["weight"]; w2 = g[dst].get(n, default)["weight"]
        c = c1 + c2
        return {"count": c, "weight": (c1 * w1 + c2 * w2) / max(c, 1)}

    def merge(g, src, dst):
        pass

    lab2 = graph.merge_hierarchical(sp, rag, thresh=merge_thresh, rag_copy=False,
                                    in_place_merge=True, merge_func=merge, weight_func=weight)
    out = np.full(mask.shape, -1, np.int32)
    _, inv = np.unique(lab2[mask], return_inverse=True)
    out[mask] = inv
    return out


def refine_region(fg: np.ndarray, reg: np.ndarray, max_rmse: float, max_stops: int,
                  min_area: int, depth: int = 0, max_depth: int = 5) -> list[tuple]:
    """Ajusta gradiente; se o erro passar de max_rmse, divide a região em 2 (k-means em
    Lab + posição, para partes compactas) e recursa. Retorna [(mask, fit), ...]."""
    if reg.sum() < min_area:
        return []
    fit = fit_best(fg, _erode(reg, 1), max_stops=max_stops, tol=1.5)
    if fit.get("rmse", 0) <= max_rmse or depth >= max_depth or reg.sum() < 6 * min_area:
        return [(reg, fit)]
    from skimage import color
    ys, xs = np.nonzero(reg)
    lab = color.rgb2lab(fg[ys, xs][None].astype(np.uint8))[0]
    feat = np.column_stack([lab, xs * 0.6, ys * 0.6]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, _ = cv2.kmeans(feat, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for c in (0, 1):
        sub = np.zeros_like(reg)
        sub[ys[lbl[:, 0] == c], xs[lbl[:, 0] == c]] = True
        # mantém só componentes conexos relevantes; resto volta para o irmão via base/blur
        sub = cv2.morphologyEx(sub.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        out += refine_region(fg, sub, max_rmse, max_stops, min_area, depth + 1, max_depth)
    return out


def add_segmented(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str,
                  upsample: int = 6, n_segments: int = 600, merge_thresh: float = 0.08,
                  min_area: int = 25, max_stops: int = 3, tol: float = 2.0,
                  soften: float = 0.6, opttolerance: float = 0.5, max_rmse: float = 7.0) -> list[dict]:
    """Elemento sombreado: contorno nítido + regiões delimitadas por arestas reais, cada uma
    com seu gradiente. `soften` aplica um feGaussianBlur leve só nas camadas internas
    (o clip do contorno mantém a silhueta nítida) para esconder costuras entre regiões."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
    clip = doc.add_clip_path(gid + "-clip", outline)
    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    base = fit_best(fg, _erode(full, 2), max_stops=4, tol=tol)
    doc.add_path(outline, fill_from_fit(doc, base, gid + "-base"), id=gid + "-base-shape")

    sub = fg[y0:y1, x0:x1]
    labels_c = segment_by_edges(sub, a > 0.5, n_segments, merge_thresh=merge_thresh)
    labels = np.full(alpha.shape, -1, np.int32)
    labels[y0:y1, x0:x1] = labels_c
    n = labels.max() + 1
    filt = ""
    if soften > 0:
        doc.defs.append(f'<filter id="{gid}-soft" x="-5%" y="-5%" width="110%" height="110%">'
                        f'<feGaussianBlur stdDeviation="{soften}"/></filter>')
        filt = f' filter="url(#{gid}-soft)"'
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")
    doc._emit(f'<g{filt}>'); doc._stack.append("g")
    fits = []
    regions = []
    for l in range(n):
        regions += refine_region(fg, labels == l, max_rmse, max_stops, min_area)
    regions.sort(key=lambda rf: -rf[0].sum())
    for i, (reg, fit) in enumerate(regions):
        r = cv2.GaussianBlur(reg[y0:y1, x0:x1].astype(np.float32), (0, 0), REGION_SMOOTH)
        d = trace_soft_alpha(r, 0.4, upsample, offset=(x0, y0), opttolerance=opttolerance,
                             turdsize=upsample * upsample * 4)
        if not d.strip():
            continue
        doc.add_path(d, fill_from_fit(doc, fit, f"{gid}-g{i}"), id=f"{gid}-p{i}")
        fits.append(fit)
    for _ in range(2):
        doc._stack.pop(); doc._emit("</g>")
    return fits


def add_shaded(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str, k: int = 10,
               upsample: int = 6, min_area: int = 30, smooth: float = 1.2, max_stops: int = 3,
               tol: float = 2.0, base_stops: int = 4, opttolerance: float = 0.5) -> list[dict]:
    """Elemento sombreado/3D: contorno + regiões de cor (k-means Lab), cada uma com gradiente.

    Ordem: base (contorno inteiro, gradiente geral) -> regiões da maior para a menor,
    todas recortadas pelo contorno (clipPath), com leve sobreposição para não deixar frestas.
    """
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
    clip = doc.add_clip_path(gid + "-clip", outline)

    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    base = fit_best(fg, _erode(full, 2), max_stops=base_stops, tol=tol)
    doc.add_path(outline, fill_from_fit(doc, base, gid + "-base"), id=gid + "-base-shape")

    core = full & (alpha > 0.85)
    labels, palette = quantize(fg, core, k)
    labels = clean_labels(labels, min_area=min_area, iterations=2)
    # pixels de borda (alpha parcial) herdam o rótulo vizinho mais próximo
    fits = []
    order = sorted(range(k), key=lambda l: -(labels == l).sum())
    for i, l in enumerate(order):
        reg = labels == l
        if reg.sum() < min_area:
            continue
        r = reg[y0:y1, x0:x1].astype(np.float32)
        if smooth > 0:
            r = cv2.GaussianBlur(r, (0, 0), smooth)
        # limiar < 0.5 => sobreposição leve com vizinhos (sem frestas)
        d = trace_soft_alpha(r, 0.42, upsample, offset=(x0, y0), opttolerance=opttolerance,
                             turdsize=upsample * upsample * 4)
        if not d.strip():
            continue
        fit = _fit(fg, reg, max_stops, tol, erode=1)
        doc.add_path(d, fill_from_fit(doc, fit, f"{gid}-g{i}"), clip=clip, id=f"{gid}-p{i}")
        fits.append(fit)
    return fits


def split_bands(fg_smooth: np.ndarray, reg: np.ndarray, max_rmse: float, max_stops: int,
                min_area: int, depth: int = 0, max_depth: int = 3) -> list[np.ndarray]:
    """Divide uma peça em faixas de sombreamento: k-means(2) só em COR (Lab) da imagem
    desfocada, então as fronteiras seguem isolinhas suaves (chanfros/brilhos), sem manchas."""
    if reg.sum() < min_area:
        return []
    fit = fit_best(fg_smooth, _erode(reg, 1), max_stops=max_stops, tol=1.5)
    if fit.get("rmse", 0) <= max_rmse or depth >= max_depth or reg.sum() < 8 * min_area:
        return [reg]
    from skimage import color
    ys, xs = np.nonzero(reg)
    lab = color.rgb2lab(fg_smooth[ys, xs][None].astype(np.uint8))[0].astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, _ = cv2.kmeans(lab, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for c in (0, 1):
        sub = np.zeros(reg.shape, np.float32)
        sub[ys[lbl[:, 0] == c], xs[lbl[:, 0] == c]] = 1
        sub = (cv2.GaussianBlur(sub, (0, 0), 2.0) > 0.5) & reg   # fronteira lisa
        out += split_bands(fg_smooth, sub, max_rmse, max_stops, min_area, depth + 1, max_depth)
    return out


def split_along_stroke(obj: np.ndarray, spacing: float | None = None,
                       min_area: int = 40) -> list[np.ndarray]:
    """Divide um traço (fita) em segmentos ao longo do esqueleto: amostra pontos do esqueleto
    espaçados de `spacing` (padrão ≈ 1.3× a largura do traço) e atribui cada pixel ao ponto mais
    próximo (Voronoi). Os cortes ficam perpendiculares ao traço e cada segmento é quase reto,
    então um gradiente linear o descreve bem."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    if obj.sum() < min_area:
        return []
    dist = ndimage.distance_transform_edt(obj)
    sk = skeletonize(cv2.GaussianBlur(obj.astype(np.float32), (0, 0), 2) > 0.5) & obj
    if sk.sum() == 0:
        return [obj]
    width = 2 * np.median(dist[sk])
    spacing = spacing or max(1.3 * width, 8)
    ys, xs = np.nonzero(sk)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    # amostragem gulosa por ponto mais distante, até cobrir o esqueleto com raio spacing/2
    chosen = [0]
    dmin = np.linalg.norm(pts - pts[0], axis=1)
    while dmin.max() > spacing / 2:
        i = int(dmin.argmax()); chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[i], axis=1))
    seeds = pts[chosen]
    oy, ox = np.nonzero(obj)
    d2 = ((ox[:, None] - seeds[None, :, 0]) ** 2 + (oy[:, None] - seeds[None, :, 1]) ** 2)
    lbl = d2.argmin(1)
    out = []
    for c in range(len(seeds)):
        m = np.zeros(obj.shape, bool)
        m[oy[lbl == c], ox[lbl == c]] = True
        if m.sum() >= min_area:
            out.append(m)
    return out or [obj]


def partition_fill(regions: list[np.ndarray], full: np.ndarray, margin: int = 4) -> list[np.ndarray]:
    """Transforma regiões numa partição COMPLETA da forma + margem externa: todo pixel
    (dentro de `full` dilatado por `margin`) vai para a região mais próxima. Assim não sobra
    base aparecendo em frestas/bordas; o clipPath do contorno corta o excesso."""
    from scipy import ndimage
    lab = np.full(full.shape, -1, np.int32)
    for i, r in enumerate(regions):
        lab[r & (lab < 0)] = i
    _, (iy, ix) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
    near = lab[iy, ix]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    area = cv2.dilate(full.astype(np.uint8), k).astype(bool)
    return [(near == i) & area for i in range(len(regions))]


def add_structured(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str,
                   upsample: int = 6, object_thresh: float = 0.2, max_rmse: float = 9.0,
                   max_stops: int = 3, min_area: int = 60, soften: float = 0.0,
                   opttolerance: float = 0.5, optimizer=None, mode: str = "sweep",
                   spacing: float | None = None) -> list[dict]:
    """Sombreados com cor uniforme: peças (segmentação por arestas grossa) -> faixas de
    sombreamento suaves por peça -> gradiente por faixa -> (opcional) otimização CONJUNTA
    dos gradientes (`optimizer(layers)`), para vizinhos concordarem nas fronteiras."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    fg_s = cv2.GaussianBlur(fg, (0, 0), 1.5)
    objs = segment_by_edges(fg[y0:y1, x0:x1], a > 0.5, 600, merge_thresh=object_thresh)
    regions, metas = [], []
    for l in range(objs.max() + 1):
        o = np.zeros(alpha.shape, bool)
        o[y0:y1, x0:x1] = objs == l
        if mode == "bevel":
            metas += split_bevel(o, fg_s, spacing=spacing, min_area=min_area, meta=True)
        elif mode == "sweep":
            regions += split_along_stroke(o, spacing=spacing, min_area=min_area)
        else:
            regions += split_bands(fg_s, o, max_rmse, max_stops, min_area)
    if metas:
        regions = [m["mask"] for m in metas]
    regions = partition_fill(regions, full, margin=4)
    for m, r in zip(metas, regions):
        m["mask"] = r
    if metas:
        metas.sort(key=lambda m: -m["mask"].sum())
        regions = [m["mask"] for m in metas]
    else:
        regions.sort(key=lambda r: -r.sum())

    layers = [{"d": outline, "clip": False, "mask": full,
               "fit": fit_best(fg, _erode(full, 2), max_stops=4, tol=2.0)}]
    for k, reg in enumerate(regions):
        r = cv2.GaussianBlur(reg[y0:y1, x0:x1].astype(np.float32), (0, 0), 2.0)
        d = trace_soft_alpha(r, 0.4, upsample, offset=(x0, y0), opttolerance=opttolerance,
                             alphamax=1.2, turdsize=upsample * upsample * 6)
        if d.strip():
            inner = reg & full & (alpha > 0.9)  # ajuste só com pixels de dentro da forma
            fit = fit_continuous(fg_s, metas[k]) if metas else None
            if fit is None:
                fit = _fit(fg, inner if inner.sum() > 20 else reg & full, max_stops, 2.0, erode=0)
            layers.append({"d": d, "clip": True, "mask": reg, "fit": fit})
    if optimizer is not None:
        optimizer(layers, outline)

    clip = doc.add_clip_path(gid + "-clip", outline)
    doc.add_path(outline, fill_from_fit(doc, layers[0]["fit"], gid + "-base"), id=gid + "-base-shape")
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")
    if soften > 0:
        doc.defs.append(f'<filter id="{gid}-soft" x="-5%" y="-5%" width="110%" height="110%">'
                        f'<feGaussianBlur stdDeviation="{soften}"/></filter>')
        doc._emit(f'<g filter="url(#{gid}-soft)">'); doc._stack.append("g")
    for i, L in enumerate(layers[1:]):
        doc.add_path(L["d"], fill_from_fit(doc, L["fit"], f"{gid}-g{i}"), id=f"{gid}-p{i}")
    while doc._stack:
        doc._stack.pop(); doc._emit("</g>")
    print(f"[{gid}] {len(layers) - 1} regiões")
    return [L["fit"] for L in layers]


def split_bevel(obj: np.ndarray, fg: np.ndarray, spacing: float | None = None,
                min_area: int = 40, max_offset: float = 0.4, min_gain: float = 0.25,
                meta: bool = False) -> list:
    """Como split_along_stroke, mas cada segmento pode ser dividido em 2 faixas por uma linha
    PARALELA ao eixo local do traço (chanfro / linha de brilho). A posição da linha é a que
    melhor separa as cores (busca 1D); só divide se reduzir a variância em `min_gain`."""
    from scipy import ndimage
    from skimage import color
    from skimage.morphology import skeletonize
    if obj.sum() < min_area:
        return []
    dist = ndimage.distance_transform_edt(obj)
    sk = skeletonize(cv2.GaussianBlur(obj.astype(np.float32), (0, 0), 2) > 0.5) & obj
    if sk.sum() < 3:
        return [obj]
    width = 2 * np.median(dist[sk])
    spacing = spacing or max(1.3 * width, 8)
    ys, xs = np.nonzero(sk)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    chosen = [0]
    dmin = np.linalg.norm(pts - pts[0], axis=1)
    while dmin.max() > spacing / 2:
        i = int(dmin.argmax()); chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[i], axis=1))
    seeds = pts[chosen]
    oy, ox = np.nonzero(obj)
    lbl = ((ox[:, None] - seeds[None, :, 0]) ** 2 + (oy[:, None] - seeds[None, :, 1]) ** 2).argmin(1)
    lab = color.rgb2lab(fg[oy, ox][None].astype(np.uint8))[0]
    out = []
    for c, s in enumerate(seeds):
        sel = lbl == c
        if sel.sum() < min_area:
            continue
        cx, cy = ox[sel], oy[sel]
        near = np.linalg.norm(pts - s, axis=1) < spacing * 0.75
        q = pts[near] - pts[near].mean(0)
        tan = np.linalg.svd(q, full_matrices=False)[2][0] if len(q) > 2 else np.array([1.0, 0.0])
        nrm = np.array([-tan[1], tan[0]])
        sd = (cx - s[0]) * nrm[0] + (cy - s[1]) * nrm[1]  # distância assinada ao eixo
        L = lab[sel]
        tot = ((L - L.mean(0)) ** 2).sum()
        best, bt = 0.0, None
        for t in np.linspace(-max_offset * width, max_offset * width, 17):
            a, b = sd < t, sd >= t
            if a.sum() < min_area / 2 or b.sum() < min_area / 2:
                continue
            v = ((L[a] - L[a].mean(0)) ** 2).sum() + ((L[b] - L[b].mean(0)) ** 2).sum()
            g = 1 - v / max(tot, 1e-6)
            if g > best:
                best, bt = g, t
        split = bt is not None and best >= min_gain
        parts = [(sd < bt, -1), (sd >= bt, 1)] if split else [(np.ones_like(sd, bool), 0)]
        for pm, side in parts:
            m = np.zeros(obj.shape, bool)
            m[cy[pm], cx[pm]] = True
            if m.sum() >= min_area // 2:
                if meta:
                    pr = (cx[pm] - s[0]) * tan[0] + (cy[pm] - s[1]) * tan[1]
                    out.append({"mask": m, "obj": obj, "seed": s, "tan": tan, "nrm": nrm,
                                "cut": bt if split else None, "side": side,
                                "amin": float(pr.min()), "amax": float(pr.max())})
                else:
                    out.append(m)
    return out or ([{"mask": obj, "obj": obj, "seed": None}] if meta else [obj])


def fit_continuous(fg: np.ndarray, R: dict, band: float = 2.5) -> dict | None:
    """Gradiente ao longo do eixo do segmento com cores das EXTREMIDADES medidas numa faixa
    que atravessa a emenda (mesmos pixels que o vizinho usa) -> continuidade C0 entre
    segmentos. Stop do meio = cor do centro do segmento."""
    s, t, n = R.get("seed"), R.get("tan"), R.get("nrm")
    if s is None:
        return None
    ys, xs = np.nonzero(R["obj"])
    pr = (xs - s[0]) * t[0] + (ys - s[1]) * t[1]
    sd = (xs - s[0]) * n[0] + (ys - s[1]) * n[1]
    if R["cut"] is not None:
        same = (sd < R["cut"]) if R["side"] < 0 else (sd >= R["cut"])
    else:
        same = np.ones_like(sd, bool)
    near = np.hypot(xs - s[0], ys - s[1]) < (R["amax"] - R["amin"]) * 1.5 + 10
    cols = []
    for a in (R["amin"], (R["amin"] + R["amax"]) / 2, R["amax"]):
        sel = same & near & (np.abs(pr - a) < band)
        if sel.sum() < 3:
            return None
        cols.append(np.median(fg[ys[sel], xs[sel]].astype(np.float32), axis=0))
    hexs = ["#%02x%02x%02x" % tuple(int(round(v)) for v in np.clip(c, 0, 255)) for c in cols]
    p1 = s + t * R["amin"]; p2 = s + t * R["amax"]
    if np.hypot(*(p2 - p1)) < 1:
        return None
    return {"type": "linear", "x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]),
            "y2": float(p2[1]), "stops": [(0.0, hexs[0]), (0.5, hexs[1]), (1.0, hexs[2])], "rmse": 0.0}


def split_tone(obj: np.ndarray, fg_s: np.ndarray, min_gain: float = 0.35, min_area: int = 60,
               close: int = 2) -> list[np.ndarray]:
    """Divide uma peça em faixas claro/escuro pela isolinha de luminosidade (Otsu no L da
    imagem suavizada). Fronteiras lisas = linhas de brilho/chanfro. Só divide se a separação
    explicar >= min_gain da variância. Recursivo (até 3 tons)."""
    from skimage import color
    from skimage.filters import threshold_otsu
    if obj.sum() < 2 * min_area:
        return [obj]
    L = color.rgb2lab(fg_s)[..., 0]
    v = L[obj]
    if v.std() < 2.5:
        return [obj]
    t = threshold_otsu(v)
    hi = obj & (L >= t)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close + 1,) * 2)
    hi = cv2.morphologyEx(hi.astype(np.uint8), cv2.MORPH_OPEN, k)
    hi = cv2.morphologyEx(hi, cv2.MORPH_CLOSE, k).astype(bool) & obj
    hi = (cv2.GaussianBlur(hi.astype(np.float32), (0, 0), 1.5) > 0.5) & obj
    lo = obj & ~hi
    lo = cv2.morphologyEx(lo.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    if hi.sum() < min_area or lo.sum() < min_area:
        return [obj]
    gain = 1 - (((L[hi] - L[hi].mean()) ** 2).sum() + ((L[lo] - L[lo].mean()) ** 2).sum()) / \
        (((v - v.mean()) ** 2).sum() + 1e-6)
    if gain < min_gain:
        return [obj]
    out = []
    for part in (hi, lo):  # componentes pequenas voltam para o vizinho via partition_fill depois
        n, lab, st, _ = cv2.connectedComponentsWithStats(part.astype(np.uint8), 8)
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= min_area:
                out.append(lab == i)
    return out or [obj]


def _trace_region(mask: np.ndarray, bbox, threshold: float = 0.5, upsample: int = 6,
                  blur: float = 0.0, smooth: float = 0.0, opttolerance: float = 0.5,
                  alphamax: float = 1.1, turdsize: int | None = None) -> str:
    """Traça uma sub-região recortando ao seu bbox justo (5-15x mais rápido que o bbox inteiro)."""
    x0, y0, x1, y1 = bbox
    sub = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if len(ys) == 0:
        return ""
    pad = int(np.ceil(3.0 * (blur + smooth) + 4))
    rx0 = max(0, int(xs.min()) - pad)
    ry0 = max(0, int(ys.min()) - pad)
    rx1 = min(sub.shape[1], int(xs.max()) + 1 + pad)
    ry1 = min(sub.shape[0], int(ys.max()) + 1 + pad)
    crop = sub[ry0:ry1, rx0:rx1].astype(np.float32)
    if blur > 0:
        crop = cv2.GaussianBlur(crop, (0, 0), blur)
    kw = {"opttolerance": opttolerance, "alphamax": alphamax}
    if turdsize is not None:
        kw["turdsize"] = turdsize
    return trace_soft_alpha(crop, threshold, upsample, offset=(x0 + rx0, y0 + ry0),
                            smooth=smooth, **kw)


def _try_clean_gradient_split(fg: np.ndarray, comp: np.ndarray, inner_px: np.ndarray,
                              min_area: int = 80, max_rmse: float = 8.5,
                              edge_ratio: float = 0.16) -> list[tuple[np.ndarray, dict, bool]] | None:
    """Tenta separar um componente conexo composto por 2–3 formas sobrepostas de gradientes
    distintos (ex.: fita laranja cruzando fita roxa) por agrupamento Lab + verificação de
    aresta nítida. Evita serrilhado de SLIC e preserva pontas finas; se as partes não forem
    gradientes limpos com fronteira nítida (ex.: fita 3D com reflexos), retorna None."""
    from skimage import color
    ys, xs = np.nonzero(comp)
    if len(ys) < 4 * min_area:
        return None
    y0, y1 = max(0, int(ys.min()) - 2), min(comp.shape[0], int(ys.max()) + 3)
    x0, x1 = max(0, int(xs.min()) - 2), min(comp.shape[1], int(xs.max()) + 3)
    sub_fg = fg[y0:y1, x0:x1]
    sub_m = comp[y0:y1, x0:x1]
    sub_in = (comp & inner_px)[y0:y1, x0:x1]
    if sub_in.sum() < 4 * min_area:
        return None

    lab = color.rgb2lab(sub_fg).astype(np.float32)
    lab_s = cv2.GaussianBlur(lab, (0, 0), 0.7)
    gx = cv2.Sobel(lab_s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(lab_s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    E = np.sqrt((gx ** 2 + gy ** 2).sum(-1))
    k1 = np.ones((3, 3), np.uint8)

    pts = lab[sub_in]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    for k in (2, 3):
        cv2.setRNGSeed(0)
        _, lbl_in, centers = cv2.kmeans(pts, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        # Classifica TODOS os pixels de sub_m pelo centróide Lab mais próximo (preserva pontas finas)
        all_lab = lab[sub_m]
        d2 = ((all_lab[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        all_lbl = d2.argmin(1)
        lmap = np.full(sub_m.shape, -1, np.int32)
        lmap[sub_m] = all_lbl
        lmap = clean_labels(lmap, min_area=max(min_area // 2, 25), iterations=2)

        parts = [lmap == c for c in range(k) if (lmap == c).sum() >= min_area]
        if len(parts) < 2:
            continue

        # Funde clusters vizinhos com fronteira suave (ex.: rosa→roxo num mesmo arco)
        merged = True
        while merged and len(parts) > 1:
            merged = False
            for i in range(len(parts)):
                di = cv2.dilate(parts[i].astype(np.uint8), k1).astype(bool)
                for j in range(i + 1, len(parts)):
                    bd = di & cv2.dilate(parts[j].astype(np.uint8), k1).astype(bool) & sub_in
                    if bd.sum() < 10:
                        continue
                    ci = lab[parts[i] & sub_in].mean(0) if (parts[i] & sub_in).any() else centers[0]
                    cj = lab[parts[j] & sub_in].mean(0) if (parts[j] & sub_in).any() else centers[0]
                    dij = float(np.linalg.norm(ci - cj))
                    if dij < 18.0 or float(np.median(E[bd])) < edge_ratio * dij:
                        parts[i] = parts[i] | parts[j]
                        del parts[j]
                        merged = True
                        break
                if merged:
                    break
        if len(parts) < 2:
            continue

        # Ajusta 1 gradiente por parte e exige que todas fiquem limpas (rmse <= max_rmse)
        res = []
        all_clean = True
        for pm in parts:
            full_p = np.zeros(comp.shape, bool)
            full_p[y0:y1, x0:x1] = pm
            p_in = _core(full_p & inner_px, 1)
            fit = fit_best(fg, p_in if p_in.sum() > 20 else full_p, max_stops=4, tol=1.5)
            if fit["rmse"] > max_rmse:
                all_clean = False
                break
            res.append((full_p, fit, fit["rmse"] <= 5.5))
        if all_clean and len(res) >= 2:
            # Partição completa sem frestas dentro do componente
            filled = partition_fill([r[0] for r in res], comp, margin=3)
            return [(m, r[1], r[2]) for m, r in zip(filled, res)]
    return None


def _sample_2d_patches(mask: np.ndarray, spacing: float | None = None,
                       min_area: int = 40, max_patches: int = 32) -> tuple[list[np.ndarray], float]:
    """Particiona uma peça em patches 2D compactos e regulares (Voronoi) para mistura
    suave de cores tanto ao longo quanto através da largura da forma."""
    from scipy import ndimage
    area = int(mask.sum())
    if area < 2 * min_area:
        return [mask], 20.0
    dist = ndimage.distance_transform_edt(mask)
    hw = float(np.percentile(dist[mask], 75))
    sp = float(spacing) if spacing else float(np.clip(max(1.7 * hw, np.sqrt(area / max_patches)), 22.0, 95.0))
    # Sementes preferencialmente no miolo para evitar patches finos nas bordas
    core = mask & (dist >= max(1.0, 0.3 * hw))
    sy, sx = np.nonzero(core if core.sum() >= 20 else mask)
    pts = np.column_stack([sx, sy]).astype(np.float32)
    if len(pts) > 6000:
        idx = np.linspace(0, len(pts) - 1, 6000, dtype=int)
        pts = pts[idx]
    # Amostragem gulosa por ponto mais distante (determinística)
    chosen = [0]
    dmin = np.linalg.norm(pts - pts[0], axis=1)
    while len(chosen) < max_patches and dmin.max() > 0.65 * sp:
        i = int(dmin.argmax())
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[i], axis=1))
    seeds = pts[chosen]
    if len(seeds) <= 1:
        return [mask], sp
    oy, ox = np.nonzero(mask)
    # Chunked nearest-seed para baixo uso de memória
    lbl = np.empty(len(ox), np.int32)
    step = 20000
    for s0 in range(0, len(ox), step):
        s1 = min(len(ox), s0 + step)
        d2 = (ox[s0:s1, None] - seeds[None, :, 0]) ** 2 + (oy[s0:s1, None] - seeds[None, :, 1]) ** 2
        lbl[s0:s1] = d2.argmin(1)
    out = []
    for c in range(len(seeds)):
        sel = lbl == c
        if sel.sum() >= min_area:
            m = np.zeros(mask.shape, bool)
            m[oy[sel], ox[sel]] = True
            out.append(m)
    return (out, sp) if len(out) > 1 else ([mask], sp)


def _fit_overlap_gradient(fg: np.ndarray, patch: np.ndarray, piece_inner: np.ndarray,
                          overlap_px: int, max_stops: int = 3, tol: float = 1.5) -> dict:
    """Ajusta gradiente usando o patch + anel de sobreposição (peso 0.45) dentro da peça,
    garantindo continuidade C0 de cor entre patches vizinhos."""
    pin = patch & piece_inner
    if overlap_px > 0 and pin.sum() > 15:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * overlap_px + 1, 2 * overlap_px + 1))
        dil = cv2.dilate(patch.astype(np.uint8), k).astype(bool) & piece_inner
        if dil.sum() > pin.sum():
            w = np.where(pin, 1.0, 0.45)
            return fit_best(fg, dil, max_stops=max_stops, tol=tol, weights=w)
    m = pin if pin.sum() > 15 else patch
    return fit_best(fg, m, max_stops=max_stops, tol=tol)


def _eval_fit_rgb(fit: dict, mask: np.ndarray) -> np.ndarray:
    """Avalia um dict de fit (flat/linear/radial) nos pixels de `mask` -> Nx3 float32."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros((0, 3), np.float32)

    def _hex2rgb(h: str):
        h = h.lstrip("#")
        return np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], np.float32)

    t_type = fit["type"]
    if t_type == "flat":
        return np.broadcast_to(_hex2rgb(fit["color"]), (len(ys), 3)).copy()
    stops = fit["stops"]
    offs = np.array([s[0] for s in stops], np.float32)
    cols = np.array([_hex2rgb(s[1]) for s in stops], np.float32)
    if t_type == "linear":
        dx = fit["x2"] - fit["x1"]
        dy = fit["y2"] - fit["y1"]
        den = max(dx * dx + dy * dy, 1e-6)
        u = np.clip(((xs - fit["x1"]) * dx + (ys - fit["y1"]) * dy) / den, 0.0, 1.0)
    else:
        u = np.clip(np.hypot(xs - fit["cx"], ys - fit["cy"]) / max(fit["r"], 1e-6), 0.0, 1.0)
    out = np.empty((len(ys), 3), np.float32)
    for c in range(3):
        out[:, c] = np.interp(u, offs, cols[:, c])
    return out


def _add_residual_highlights(doc: SvgDoc, fg: np.ndarray, base_rgb: np.ndarray,
                             piece_mask: np.ndarray, inner_px: np.ndarray, bbox, gid: str,
                             upsample: int = 6, opttolerance: float = 0.5,
                             min_area: int = 25) -> int:
    """Camadas de brilho/reflexo especular e vincos escuros em 3 níveis (reflexo amplo,
    núcleo especular/vinco e pico de brilho), cada uma preenchida com a cor/gradiente real
    dos pixels e feather proporcional à largura."""
    from scipy import ndimage
    from skimage import color

    x0, y0, x1, y1 = bbox
    sub_fg = fg[y0:y1, x0:x1]
    sub_cur = base_rgb[y0:y1, x0:x1].astype(np.float32).copy()
    sub_in = (piece_mask & inner_px)[y0:y1, x0:x1]
    if sub_in.sum() < 50:
        return 0

    L_orig = color.rgb2lab(sub_fg)[..., 0]
    used_filters: dict[float, str] = {}
    added = 0

    def get_filter(sigma: float) -> str:
        s = round(max(0.7, sigma) * 2.0) / 2.0
        if s not in used_filters:
            fid = f"{gid}-h{str(s).replace('.', '_')}"
            doc.defs.append(f'<filter id="{fid}" x="-25%" y="-25%" width="150%" height="150%">'
                            f'<feGaussianBlur stdDeviation="{s}"/></filter>')
            used_filters[s] = f"url(#{fid})"
        return used_filters[s]

    # 3 níveis: (1) reflexo/sombra amplo suave, (2) núcleo especular/vinco, (3) pico de brilho
    tiers = [
        {"name": "b", "hi_thr": 5.0, "lo_thr": 6.5, "min_a_hi": max(min_area * 3, 85),
         "min_a_lo": max(min_area * 4, 120), "f_scale": 0.38, "f_min": 2.0, "f_max": 8.5, "morph": 3},
        {"name": "c", "hi_thr": 8.5, "lo_thr": 10.0, "min_a_hi": max(min_area, 30),
         "min_a_lo": max(min_area * 2, 55), "f_scale": 0.24, "f_min": 0.8, "f_max": 3.0, "morph": 2},
        {"name": "p", "hi_thr": 13.0, "lo_thr": None, "min_a_hi": max(min_area, 25),
         "min_a_lo": 0, "f_scale": 0.20, "f_min": 0.7, "f_max": 2.0, "morph": 2},
    ]

    for ti, T in enumerate(tiers):
        L_cur = color.rgb2lab(np.clip(sub_cur, 0, 255).astype(np.uint8))[..., 0]
        dL = cv2.GaussianBlur((L_orig - L_cur).astype(np.float32), (0, 0), 0.8)
        km = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (T["morph"], T["morph"]))

        checks = [("hi", dL > T["hi_thr"], T["min_a_hi"])]
        if T["lo_thr"] is not None:
            checks.append(("lo", -dL > T["lo_thr"], T["min_a_lo"]))

        for kind, cond, min_a in checks:
            m = cond & sub_in
            if m.sum() < min_a:
                continue
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, km)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, km).astype(bool) & sub_in
            n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            for ci in range(1, n_cc):
                area = int(stats[ci, cv2.CC_STAT_AREA])
                if area < min_a:
                    continue
                comp = cc == ci
                dt = ndimage.distance_transform_edt(comp)
                hw = float(np.percentile(dt[comp], 80)) if comp.any() else 2.0
                feather = float(np.clip(hw * T["f_scale"], T["f_min"], T["f_max"]))

                cy, cx = np.nonzero(comp)
                pad = int(np.ceil(feather * 2.5)) + 3
                ry0, ry1 = max(0, int(cy.min()) - pad), min(sub_fg.shape[0], int(cy.max()) + 1 + pad)
                rx0, rx1 = max(0, int(cx.min()) - pad), min(sub_fg.shape[1], int(cx.max()) + 1 + pad)

                full_comp = np.zeros(fg.shape[:2], bool)
                full_comp[y0:y1, x0:x1] = comp
                fit = fit_best(fg, full_comp, max_stops=3, tol=2.0)

                a_blur = cv2.GaussianBlur(comp[ry0:ry1, rx0:rx1].astype(np.float32), (0, 0), feather)
                roi_in = sub_in[ry0:ry1, rx0:rx1] & (a_blur > 0.05)
                if roi_in.sum() < 15:
                    continue

                roi_full = np.zeros(fg.shape[:2], bool)
                roi_full[y0 + ry0:y0 + ry1, x0 + rx0:x0 + rx1] = roi_in
                paint_px = _eval_fit_rgb(fit, roi_full)
                orig_px = sub_fg[ry0:ry1, rx0:rx1][roi_in].astype(np.float32)
                cur_px = sub_cur[ry0:ry1, rx0:rx1][roi_in]
                ab = a_blur[roi_in, None]

                diff_p = ab * (paint_px - cur_px)
                den = float((diff_p ** 2).sum())
                if den < 1e-3:
                    continue
                alpha_opt = float(np.clip(((orig_px - cur_px) * diff_p).sum() / den, 0.0, 1.0))
                if alpha_opt < 0.25:
                    continue
                mse_before = float(((orig_px - cur_px) ** 2).mean())
                mse_after = float(((orig_px - (cur_px + alpha_opt * diff_p)) ** 2).mean())
                if mse_after > mse_before * 0.88:
                    continue

                blur_tr = min(1.0, max(0.4, hw * 0.14))
                d = _trace_region(full_comp, bbox, threshold=0.42, upsample=upsample,
                                  blur=blur_tr, smooth=0.3, opttolerance=opttolerance,
                                  alphamax=1.2, turdsize=upsample ** 2 * 3)
                if not d.strip():
                    continue
                furl = get_filter(feather)
                fill = fill_from_fit(doc, fit, f"{gid}-h{ti}{kind[0]}{ci}")
                op_attr = f' opacity="{alpha_opt:.3f}"' if alpha_opt < 0.98 else ""
                doc._emit(f'<path d="{d}" fill="{fill}" filter="{furl}"{op_attr} '
                          f'id="{gid}-hp{ti}{kind[0]}{ci}" fill-rule="evenodd"/>')
                sub_cur[ry0:ry1, rx0:rx1][roi_in] = cur_px + alpha_opt * diff_p
                added += 1
    return added


def add_banded(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str,
               upsample: int = 6, object_thresh: float = 0.2, soften: float = 3.0,
               spacing: float | None = None, min_area: int = 60, tone_gain: float = 0.35,
               opttolerance: float = 0.5) -> dict:
    """Sombreados, gradientes complexos e superfícies 3D com brilho/reflexo:
    1) Separa componentes conexos e arestas nítidas reais (sem cortes Otsu em gradientes suaves);
    2) Peças explicadas por 1 gradiente saem limpas (sem blur);
    3) Peças complexas usam mistura 2D contínua (patches Voronoi com ajuste sobreposto +
       blur proporcional ao espaçamento) + camadas de brilho/reflexo e vincos por resíduo."""
    from . import compare

    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    inner_px = full & (alpha > 0.9)
    H, W = fg.shape[:2]

    # 1) Componentes conexos primeiro (ex.: arcos separados em logos com gradiente)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(full[y0:y1, x0:x1].astype(np.uint8), 8)
    pieces = []
    for ci in range(1, n_cc):
        if stats[ci, cv2.CC_STAT_AREA] < max(min_area // 2, 20):
            continue
        comp = np.zeros(alpha.shape, bool)
        comp[y0:y1, x0:x1] = cc == ci
        # Se 1 gradiente já explica o componente com folga, não segmenta
        c_in = _core(comp & inner_px, 2)
        c_fit = fit_best(fg, c_in if c_in.sum() > 20 else comp, max_stops=4, tol=1.5)
        if c_fit["rmse"] <= 4.5:
            pieces.append((comp, c_fit, True))
        else:
            # Tenta separar sobreposição limpa de gradientes distintos (sem serrilhado de SLIC)
            split = _try_clean_gradient_split(fg, comp, inner_px, min_area=min_area,
                                              edge_ratio=min(0.16, float(object_thresh)))
            if split is not None:
                pieces.extend(split)
            else:
                pieces.append((comp, c_fit, False))

    if not pieces:
        base = fit_best(fg, _erode(full, 2), max_stops=4, tol=2.0)
        doc.add_path(outline, fill_from_fit(doc, base, gid + "-base"), id=gid + "-base-shape")
        return {"facets": 1, "segments": 0, "highlights": 0}

    clip = doc.add_clip_path(gid + "-clip", outline)
    base = fit_best(fg, _erode(full, 2), max_stops=4, tol=2.0)
    doc.add_path(outline, fill_from_fit(doc, base, gid + "-base"), id=gid + "-base-shape")
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")

    nseg = 0
    nhi = 0
    for fi, (F, ffit, is_simple) in enumerate(sorted(pieces, key=lambda x: -x[0].sum())):
        if is_simple:
            dF = _trace_region(F, bbox, threshold=0.46, upsample=upsample, blur=0.0, smooth=0.45,
                               opttolerance=opttolerance, alphamax=1.1, turdsize=upsample ** 2 * 4)
            if dF.strip():
                doc.add_path(dF, fill_from_fit(doc, ffit, f"{gid}-fb{fi}"), id=f"{gid}-fbase{fi}")
            continue
        dF = _trace_region(F, bbox, threshold=0.48, upsample=upsample, blur=0.8, smooth=0.5,
                           opttolerance=opttolerance, alphamax=1.1, turdsize=upsample ** 2 * 4)
        if not dF.strip():
            continue

        fclip = doc.add_clip_path(f"{gid}-f{fi}", dF)
        doc._emit(f'<g clip-path="{fclip}">'); doc._stack.append("g")
        doc.add_path(dF, fill_from_fit(doc, ffit, f"{gid}-fb{fi}"), id=f"{gid}-fbase{fi}")

        F_act = F & full
        Fin = F & inner_px
        if Fin.sum() < 20:
            Fin = F_act

        # 2) Mistura 2D suave: patches Voronoi + ajuste com sobreposição + blur proporcional
        patches, sp_used = _sample_2d_patches(F_act, spacing=spacing, min_area=max(min_area // 2, 30))
        # Blur proporcional ao tamanho do patch (escala com a resolução e respeita --soften)
        soften_eff = float(np.clip(max(soften, sp_used * 0.22 * (soften / 3.0)), 1.5, 16.0)) if soften > 0 else 0.0

        # Mini-SVG da camada base para renderizar e extrair brilhos/reflexos por resíduo exato
        mini = SvgDoc(W, H)
        mini_clip = mini.add_clip_path("mc", dF)
        mini.add_path(dF, fill_from_fit(mini, ffit, "mb"))

        if len(patches) > 1:
            margin_px = int(np.ceil(soften_eff * 2.5)) + 4
            p_filled = partition_fill(patches, F_act, margin=margin_px)
            overlap_px = max(4, int(sp_used * 0.25))
            filt_attr = ""
            if soften_eff > 0:
                fid = f"{gid}-soft{fi}"
                fdef = (f'<filter id="{fid}" x="-15%" y="-15%" width="130%" height="130%">'
                        f'<feGaussianBlur stdDeviation="{soften_eff:.2f}"/></filter>')
                doc.defs.append(fdef)
                mini.defs.append(fdef)
                filt_attr = f' filter="url(#{fid})"'
            doc._emit(f'<g{filt_attr}>'); doc._stack.append("g")
            mini._emit(f'<g clip-path="{mini_clip}"><g{filt_attr}>')
            for si, (P_raw, P_fill) in enumerate(zip(patches, p_filled)):
                if (P_raw & Fin).sum() < 10:
                    continue
                dS = _trace_region(P_fill, bbox, threshold=0.45, upsample=upsample, blur=1.2,
                                   opttolerance=opttolerance, alphamax=1.2, turdsize=upsample ** 2 * 4)
                if dS.strip():
                    sfit = _fit_overlap_gradient(fg, P_raw, Fin, overlap_px, max_stops=3, tol=1.5)
                    doc.add_path(dS, fill_from_fit(doc, sfit, f"{gid}-g{fi}-{si}"), id=f"{gid}-p{fi}-{si}")
                    mini.add_path(dS, fill_from_fit(mini, sfit, f"mg{si}"))
                    nseg += 1
            doc._stack.pop(); doc._emit("</g>")
            mini._emit("</g></g>")

        # 3) Camadas de brilho/reflexo especular e vincos escuros (resíduo exato via resvg)
        # Renderiza apenas o crop da peça para velocidade máxima
        from .svgbuild import crop_viewbox
        mini_crop = crop_viewbox(mini.to_string(pretty=False), bbox)
        bw, bh = x1 - x0, y1 - y0
        ren_crop = compare.render_svg(mini_crop, bw, bh, background=fg[y0:y1, x0:x1])
        base_full = fg.copy()
        base_full[y0:y1, x0:x1] = ren_crop
        nhi += _add_residual_highlights(doc, fg, base_full, F_act, inner_px, bbox,
                                        f"{gid}-f{fi}", upsample=upsample,
                                        opttolerance=opttolerance, min_area=max(min_area // 2, 25))

        doc._stack.pop(); doc._emit("</g>")
    doc._stack.pop(); doc._emit("</g>")
    print(f"[{gid}] {len(pieces)} peça(s), {nseg} patches, {nhi} brilho(s)/vinco(s)")
    return {"facets": len(pieces), "segments": nseg, "highlights": nhi}


def _core(mask, erode=2, min_frac=0.25):
    """Miolo erodido; em traços finos (texto pequeno) reduz a erosão p/ não sumir."""
    for e in range(erode, -1, -1):
        c = _erode(mask, e) if e else mask
        if c.sum() >= max(30, min_frac * mask.sum()):
            return c
    return mask


def palette_fit(fg: np.ndarray, mask: np.ndarray, max_k: int = 12, tol: float = 7.0,
                med_tol: float = 2.2):
    """Menor k cuja quantização (Lab) explica a região. Retorna (labels, palette, rmse) ou None.

    Critério duplo: rmse RGB <= tol E mediana da distância por pixel <= med_tol. A mediana
    separa logo chapado (pixels colados na cor do cluster; erro só na franja/ruído) de
    degradê posterizado (erro espalhado por todos os pixels): chapados ficam < 2, degradês
    reais nunca descem de ~3 mesmo com 12 cores."""
    core = _core(mask, 2)  # miolo: pixels de transição da borda não viram "cores" extras

    def _min_pal_de(pal: np.ndarray) -> float:
        if len(pal) < 2:
            return 999.0
        lab = cv2.cvtColor(pal[None].astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0]
        diff = lab[:, None, :] - lab[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        np.fill_diagonal(dist, 999.0)
        return float(dist.min())

    def q(k):
        labels, pal = quantize(fg, core, k)
        d = fg[core].astype(np.float32) - pal[labels[core]].astype(np.float32)
        return (labels, pal, float(np.sqrt((d ** 2).mean())),
                float(np.median(np.sqrt((d ** 2).mean(1)))))  # rms por canal, por pixel
    for k in range(1, max_k + 1):
        r = q(k)
        if r[2] <= tol and r[3] <= med_tol:
            # segue aumentando k enquanto a mediana ainda cai muito, mas para se já estiver
            # no piso de ruído (<= 1.2) ou se dividir uma mesma cor em dois tons quase iguais
            while k < max_k and r[3] > 1.2:
                n = q(k + 1)
                if n[3] >= 0.75 * r[3] or _min_pal_de(n[1]) < 5.0:
                    break
                k, r = k + 1, n
            return r[0], r[1], r[2]
    return None


def _edge_strength(fg):
    """Força de aresta (Sobel no Lab suavizado). Fronteira dentro de degradê ~5; aresta de faceta >=13."""
    lab = cv2.cvtColor(cv2.GaussianBlur(fg, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3) / 8
    return np.sqrt((gx ** 2 + gy ** 2).sum(-1))


def merge_gradient_regions(fg, regs, inner, tol: float = 5.0, dil: int = 3, edge_ratio: float = 0.18):
    """Funde rótulos vizinhos que juntos são UM gradiente (ex.: degradê verde→ciano que a
    quantização partiu em 2 cores chapadas com costura). Guloso: aceita a fusão se o
    gradiente da união explica os pixels internos com rmse <= tol."""
    regs = list(regs)
    k = np.ones((2 * dil + 1,) * 2, np.uint8)
    E = _edge_strength(fg)
    k1 = np.ones((3, 3), np.uint8)

    def _flat_rmse(m):
        px = fg[m].astype(np.float32)
        if len(px) < 10:
            return 99.0
        return float(np.sqrt(((px - px.mean(0)) ** 2).mean()))

    changed = True
    while changed and len(regs) > 1:
        changed = False
        best = None
        for i in range(len(regs)):
            di = cv2.dilate(regs[i].astype(np.uint8), k).astype(bool)
            ri_in = _erode(regs[i] & inner, 1)
            for j in range(i + 1, len(regs)):
                if not (di & regs[j]).any():
                    continue
                rj_in = _erode(regs[j] & inner, 1)
                ci = cv2.cvtColor(np.float32([[fg[regs[i] & inner].mean(0) / 255]]), cv2.COLOR_RGB2LAB)[0, 0] \
                    if (regs[i] & inner).any() else None
                cj = cv2.cvtColor(np.float32([[fg[regs[j] & inner].mean(0) / 255]]), cv2.COLOR_RGB2LAB)[0, 0] \
                    if (regs[j] & inner).any() else None
                dij = float(np.linalg.norm(ci - cj)) if (ci is not None and cj is not None) else 0.0
                # Duas regiões individualmente chapadas e distintas são facetas, nunca um degradê
                if dij > 6.0 and _flat_rmse(ri_in) < 2.2 and _flat_rmse(rj_in) < 2.2:
                    continue
                # fronteira com aresta nítida (facetas chapadas) não é degradê: não funde
                bd = cv2.dilate(regs[i].astype(np.uint8), k1).astype(bool) & \
                    cv2.dilate(regs[j].astype(np.uint8), k1).astype(bool) & inner
                if bd.sum() >= 10 and dij > 0:
                    if float(np.median(E[bd])) > edge_ratio * dij:
                        continue
                u = _erode((regs[i] | regs[j]) & inner, 2)
                if u.sum() < 30:
                    continue
                f = fit_best(fg, u, max_stops=4, tol=0.5)
                if f["rmse"] <= tol and (best is None or f["rmse"] < best[0]):
                    best = (f["rmse"], i, j)
        if best:
            _, i, j = best
            regs[i] = regs[i] | regs[j]
            del regs[j]
            changed = True
    return regs


def _trace_soft_region(fg: np.ndarray, regs: list[np.ndarray], idx: int, full: np.ndarray,
                       inner: np.ndarray, bbox, fits: list[dict], upsample: int = 6,
                       threshold: float = 0.48, smooth: float = 0.35,
                       opttolerance: float = 0.35, alphamax: float = 1.0) -> str:
    """Recupera cobertura sub-pixel (anti-aliasing real do PNG) na fronteira de `regs[idx]`
    com regiões vizinhas via projeção linear de cor, eliminando degraus de pixel em diagonais
    e curvas entre cores."""
    from scipy import ndimage

    x0, y0, x1, y1 = bbox
    reg_sub = regs[idx][y0:y1, x0:x1]
    ys, xs = np.nonzero(reg_sub)
    if len(ys) == 0:
        return ""
    pad = 6
    rx0 = max(0, int(xs.min()) - pad)
    ry0 = max(0, int(ys.min()) - pad)
    rx1 = min(reg_sub.shape[1], int(xs.max()) + 1 + pad)
    ry1 = min(reg_sub.shape[0], int(ys.max()) + 1 + pad)

    sy0, sy1 = y0 + ry0, y0 + ry1
    sx0, sx1 = x0 + rx0, x0 + rx1
    fg_c = fg[sy0:sy1, sx0:sx1].astype(np.float32)
    full_c = full[sy0:sy1, sx0:sx1]
    reg_c = regs[idx][sy0:sy1, sx0:sx1]
    soft = reg_c.astype(np.float32)

    # Faixa estreita (±2px) na divisão entre reg_c e outras regiões de frente
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    other_fg = full_c & ~reg_c
    band = (cv2.dilate(reg_c.astype(np.uint8), k2).astype(bool) &
            cv2.dilate(other_fg.astype(np.uint8), k2).astype(bool) & full_c)

    if band.any():
        # Mapa de rótulos das regiões no recorte
        lbl = np.full(reg_c.shape, -1, np.int32)
        for k_i, r in enumerate(regs):
            lbl[r[sy0:sy1, sx0:sx1] & full_c] = k_i
        # Para cada pixel na faixa, descobre qual região vizinha (j != idx) faz fronteira ali
        _, (ny, nx) = ndimage.distance_transform_edt(~other_fg, return_indices=True)
        nb_lbl = np.where(lbl != idx, lbl, lbl[ny, nx])

        # Cores representativas por região (mediana para chapados; local para gradientes)
        n_r = len(regs)
        flat_col = [None] * n_r
        for k_i in range(n_r):
            if fits[k_i]["type"] == "flat":
                h = fits[k_i]["color"].lstrip("#")
                flat_col[k_i] = np.array([int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)], np.float32)

        by, bx = np.nonzero(band)
        j_arr = nb_lbl[by, bx]
        valid = (j_arr >= 0) & (j_arr != idx)
        if valid.any():
            by, bx, j_arr = by[valid], bx[valid], j_arr[valid]
            I = fg_c[by, bx]
            # Cor da própria região idx nos pixels da faixa
            if flat_col[idx] is not None:
                Ci = np.broadcast_to(flat_col[idx], I.shape)
            else:
                bm = np.zeros(fg.shape[:2], bool)
                bm[sy0 + by, sx0 + bx] = True
                Ci = _eval_fit_rgb(fits[idx], bm)
                # _eval_fit_rgb ordena por row-major (by, bx já está em row-major)
            # Cor da região vizinha j nos pixels da faixa
            Cj = np.empty_like(I)
            for j in np.unique(j_arr):
                sel = j_arr == j
                if flat_col[j] is not None:
                    Cj[sel] = flat_col[j]
                else:
                    bm = np.zeros(fg.shape[:2], bool)
                    bm[sy0 + by[sel], sx0 + bx[sel]] = True
                    Cj[sel] = _eval_fit_rgb(fits[j], bm)
            d = Ci - Cj
            d2 = (d * d).sum(-1)
            good = d2 >= 64.0  # ||Ci - Cj|| >= 8 RGB
            if good.any():
                w = np.clip(((I[good] - Cj[good]) * d[good]).sum(-1) / d2[good], 0.0, 1.0)
                soft[by[good], bx[good]] = w

    return trace_soft_alpha(soft, threshold, upsample, offset=(sx0, sy0), smooth=smooth,
                            opttolerance=opttolerance, alphamax=alphamax,
                            turdsize=upsample ** 2 * 4)


def add_palette(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str, labels, palette,
                upsample: int = 6, min_area: int = 20, opttolerance: float = 0.35,
                grad_tol: float = 5.0) -> int:
    """Logo de cores chapadas: contorno + uma camada por cor (partição completa, bordas sub-pixel)."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.0)
    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    labels = clean_labels(labels, min_area=min_area, iterations=2)
    regs = [labels == k for k in range(len(palette))]
    regs = [r for r in regs if (r & full).any()]
    if not regs:  # traço fino demais p/ ter miolo: vira 1 camada
        regs = [full.copy()]
    inner = _erode(full & (alpha > 0.9), 1)
    regs = merge_gradient_regions(fg, regs, inner, tol=grad_tol) if grad_tol else regs
    regs.sort(key=lambda r: -r.sum())
    regs = partition_fill(regs, full, margin=3)
    fits, fills = [], []
    for i, r in enumerate(regs):  # cada camada: flat / linear / radial (só pixels internos)
        core = _erode(r & inner, 2)
        fit = fit_best(fg, core if core.sum() > 30 else r & full, max_stops=4, tol=1.0)
        fits.append(fit)
        fills.append(fill_from_fit(doc, fit, f"{gid}-g{i}"))
    cols = fills
    if len(regs) == 1:
        doc.add_path(outline, cols[0], id=f"{gid}-shape")
        return 1
    clip = doc.add_clip_path(gid + "-clip", outline)
    doc.add_path(outline, cols[0], id=f"{gid}-base")
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")
    for i, c in enumerate(cols[1:], start=1):
        d = _trace_soft_region(fg, regs, i, full, inner, bbox, fits, upsample=upsample,
                               threshold=0.47, smooth=0.35, opttolerance=opttolerance,
                               alphamax=1.0)
        if d.strip():
            doc.add_path(d, c, id=f"{gid}-c{i - 1}")
    doc._stack.pop(); doc._emit("</g>")
    return len(regs)
