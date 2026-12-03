"""Estratégias de alto nível: combina preprocess/trace/gradient/svgbuild por elemento."""
from __future__ import annotations

import cv2
import numpy as np

from .gradient import fit_best
from .preprocess import clean_labels, quantize
from .svgbuild import SvgDoc, fill_from_fit
from .trace import trace_soft_alpha

EDGE_SMOOTH = 0.9    # sigma (px originais) aplicado ao alpha antes do limiar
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
                         threshold: float = 0.5, opttolerance: float = 0.5) -> dict:
    """Elemento de cor única ou gradiente simples: contorno pelo alpha + 1 preenchimento ajustado."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    d = trace_soft_alpha(a, threshold, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                         opttolerance=opttolerance, alphamax=1.1)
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


def add_banded(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str,
               upsample: int = 6, object_thresh: float = 0.2, soften: float = 3.0,
               spacing: float | None = None, min_area: int = 60, tone_gain: float = 0.35,
               opttolerance: float = 0.5) -> dict:
    """Hierarquia nítido/suave: peças -> facetas de tom (fronteira NÍTIDA = linhas de brilho,
    cada faceta é um clipPath) -> segmentos ao longo da fita dentro da faceta (fronteira
    SUAVE: blur preso dentro do clip da faceta)."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
    full = np.zeros(alpha.shape, bool)
    full[y0:y1, x0:x1] = a > 0.5
    fg_s = cv2.GaussianBlur(fg, (0, 0), 2.0)
    objs = segment_by_edges(fg[y0:y1, x0:x1], a > 0.5, 600, merge_thresh=object_thresh)
    facets = []
    for l in range(objs.max() + 1):
        o = np.zeros(alpha.shape, bool)
        o[y0:y1, x0:x1] = objs == l
        if o.sum() >= min_area:
            # tons decididos só com pixels INTERNOS (franja antisserrilhada da borda é mais
            # escura e viraria uma faceta-contorno); a borda volta via partition_fill
            oi = o & _erode(full & (alpha > 0.9), 2)
            facets += split_tone(oi if oi.sum() > min_area else o, fg_s, min_gain=tone_gain,
                                 min_area=min_area)
    facets = partition_fill(facets, full, margin=4)
    inner_px = full & (alpha > 0.9)

    clip = doc.add_clip_path(gid + "-clip", outline)
    base = fit_best(fg, _erode(full, 2), max_stops=4, tol=2.0)
    doc.add_path(outline, fill_from_fit(doc, base, gid + "-base"), id=gid + "-base-shape")
    doc.defs.append(f'<filter id="{gid}-soft" x="-10%" y="-10%" width="120%" height="120%">'
                    f'<feGaussianBlur stdDeviation="{soften}"/></filter>')
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")
    nseg = 0
    for fi, F in enumerate(sorted(facets, key=lambda m: -m.sum())):
        rf = cv2.GaussianBlur(F[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.0)
        dF = trace_soft_alpha(rf, 0.5, upsample, offset=(x0, y0), smooth=0.6,
                              opttolerance=opttolerance, alphamax=1.1, turdsize=upsample ** 2 * 6)
        if not dF.strip():
            continue
        fclip = doc.add_clip_path(f"{gid}-f{fi}", dF)
        Fin = F & inner_px
        if Fin.sum() < 10:
            Fin = F & full
        ffit = fit_best(fg, Fin, max_stops=3, tol=2.0)
        doc._emit(f'<g clip-path="{fclip}">'); doc._stack.append("g")
        doc.add_path(dF, fill_from_fit(doc, ffit, f"{gid}-fb{fi}"), id=f"{gid}-fbase{fi}")
        segs = split_along_stroke(F & full, spacing=spacing, min_area=min_area // 2)
        if len(segs) > 1:
            segs = partition_fill(segs, F, margin=int(np.ceil(soften * 2)) + 2)
            doc._emit(f'<g filter="url(#{gid}-soft)">'); doc._stack.append("g")
            for si, S in enumerate(segs):
                Sin = S & Fin
                if Sin.sum() < 10:
                    continue
                rs = cv2.GaussianBlur(S[y0:y1, x0:x1].astype(np.float32), (0, 0), 1.5)
                dS = trace_soft_alpha(rs, 0.45, upsample, offset=(x0, y0), opttolerance=opttolerance,
                                      alphamax=1.2, turdsize=upsample ** 2 * 6)
                if dS.strip():
                    sfit = fit_best(fg, Sin, max_stops=3, tol=2.0)
                    doc.add_path(dS, fill_from_fit(doc, sfit, f"{gid}-g{fi}-{si}"), id=f"{gid}-p{fi}-{si}")
                    nseg += 1
            doc._stack.pop(); doc._emit("</g>")
        doc._stack.pop(); doc._emit("</g>")
    doc._stack.pop(); doc._emit("</g>")
    print(f"[{gid}] {len(facets)} facetas, {nseg} segmentos")
    return {"facets": len(facets), "segments": nseg}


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

    def q(k):
        labels, pal = quantize(fg, core, k)
        d = fg[core].astype(np.float32) - pal[labels[core]].astype(np.float32)
        return (labels, pal, float(np.sqrt((d ** 2).mean())),
                float(np.median(np.sqrt((d ** 2).mean(1)))))  # rms por canal, por pixel
    for k in range(1, max_k + 1):
        r = q(k)
        if r[2] <= tol and r[3] <= med_tol:
            # segue aumentando k enquanto a mediana ainda cai muito: duas cores parecidas
            # (ex.: 2 tons de teal em facetas vizinhas) podem ter ficado no mesmo cluster
            while k < max_k:
                n = q(k + 1)
                if n[3] >= 0.75 * r[3]:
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
    changed = True
    while changed and len(regs) > 1:
        changed = False
        best = None
        for i in range(len(regs)):
            di = cv2.dilate(regs[i].astype(np.uint8), k).astype(bool)
            for j in range(i + 1, len(regs)):
                if not (di & regs[j]).any():
                    continue
                # fronteira com aresta nítida (facetas chapadas) não é degradê: não funde
                bd = cv2.dilate(regs[i].astype(np.uint8), k1).astype(bool) &                      cv2.dilate(regs[j].astype(np.uint8), k1).astype(bool) & inner
                if bd.sum() >= 10:
                    # aresta = salto concentrado: força na fronteira ~ diferença inteira entre as
                    # cores (facetas: razão >= 0.23); num degradê o salto se espalha (cérebro: 0.12)
                    ci = cv2.cvtColor(np.float32([[fg[regs[i] & inner].mean(0) / 255]]), cv2.COLOR_RGB2LAB)[0, 0]                         if (regs[i] & inner).any() else None
                    cj = cv2.cvtColor(np.float32([[fg[regs[j] & inner].mean(0) / 255]]), cv2.COLOR_RGB2LAB)[0, 0]                         if (regs[j] & inner).any() else None
                    if ci is not None and cj is not None:
                        dij = float(np.linalg.norm(ci - cj))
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


def add_palette(doc: SvgDoc, fg: np.ndarray, alpha: np.ndarray, bbox, gid: str, labels, palette,
                upsample: int = 6, min_area: int = 20, opttolerance: float = 0.5,
                grad_tol: float = 5.0) -> int:
    """Logo de cores chapadas: contorno + uma camada por cor (partição completa, sem frestas)."""
    x0, y0, x1, y1 = bbox
    a = alpha[y0:y1, x0:x1]
    outline = trace_soft_alpha(a, 0.5, upsample, offset=(x0, y0), smooth=EDGE_SMOOTH,
                               opttolerance=opttolerance, alphamax=1.1)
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
    fills = []
    for i, r in enumerate(regs):  # cada camada: flat / linear / radial (só pixels internos)
        core = _erode(r & inner, 2)
        fit = fit_best(fg, core if core.sum() > 30 else r & full, max_stops=4, tol=1.0)
        fills.append(fill_from_fit(doc, fit, f"{gid}-g{i}"))
    cols = fills
    if len(regs) == 1:
        doc.add_path(outline, cols[0], id=f"{gid}-shape")
        return 1
    clip = doc.add_clip_path(gid + "-clip", outline)
    doc.add_path(outline, cols[0], id=f"{gid}-base")
    doc._emit(f'<g clip-path="{clip}">'); doc._stack.append("g")
    for i, (r, c) in enumerate(zip(regs[1:], cols[1:])):
        rr = cv2.GaussianBlur(r[y0:y1, x0:x1].astype(np.float32), (0, 0), 0.7)
        d = trace_soft_alpha(rr, 0.5, upsample, offset=(x0, y0), smooth=0.5,
                             opttolerance=opttolerance, alphamax=1.1, turdsize=upsample ** 2 * 4)
        if d.strip():
            doc.add_path(d, c, id=f"{gid}-c{i}")
    doc._stack.pop(); doc._emit("</g>")
    return len(regs)
