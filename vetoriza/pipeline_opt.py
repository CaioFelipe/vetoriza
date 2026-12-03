"""Adaptador: liga pipeline.add_structured ao otimizador conjunto de gradientes (optimize.py)."""
from __future__ import annotations

import numpy as np

from .optimize import optimize_fills, rasterize_path


def make_optimizer(target_rgb: np.ndarray, width: int, height: int, crop, iters: int = 200,
                   soften: float = 0.0, n_stops: int = 4, smooth_reg: float = 0.05):
    """Retorna callback(layers, outline) que reotimiza layers[i]["fit"] em conjunto.

    Modelo igual ao SVG emitido: base = contorno; regiões (sem clip individual, pois o clip do
    grupo vem DEPOIS do blur) compostas em grupo e borradas por `soften` (feGaussianBlur).
    A perda só conta pixels dentro da forma, onde o clip não interfere.
    """
    def run(layers, outline):
        masks = [rasterize_path(L["d"], width, height) for L in layers]
        inside = rasterize_path(outline, width, height) > 0.5
        fits = optimize_fills(target_rgb, masks, [L["fit"] for L in layers],
                              weight=inside.astype(np.float32), iters=iters, lr=1.0,
                              color_lr=0.01, n_stops=n_stops, smooth_reg=smooth_reg, crop=crop,
                              blur_sigma=soften, blur_from=1)
        for L, f in zip(layers, fits):
            L["fit"] = f
    return run
