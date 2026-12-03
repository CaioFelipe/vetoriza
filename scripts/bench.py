"""Roda o comando genérico em todas as imagens de input/bench e monta folhas de comparação.

python scripts/bench.py [pasta=input/bench] [saida=work/bench]
Para cada imagem: output em <saida>/<nome>/, folha <saida>/<nome>_cmp.png (original | vetor),
e um resumo em <saida>/bench.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vetoriza import compare, preprocess  # noqa: E402

src = Path(sys.argv[1] if len(sys.argv) > 1 else "input/bench")
dst = Path(sys.argv[2] if len(sys.argv) > 2 else "work/bench")
dst.mkdir(parents=True, exist_ok=True)
summary = {}
for img_path in sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")):
    name = img_path.stem
    out = dst / name
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "vetoriza", str(img_path), "-o", str(out), "--name", name],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t
    log = (r.stdout + r.stderr)[-3000:]
    entry = {"ok": r.returncode == 0, "seconds": round(dt, 1), "log": log}
    if r.returncode == 0:
        rep = out / "report"
        js = rep / f"{name}_summary.json"
        if js.exists():
            entry["summary"] = json.loads(js.read_text(encoding="utf-8"))
        full = sorted(rep.glob("*_full.svg"))
        img = preprocess.load_rgb(str(img_path))
        H, W = img.shape[:2]
        canvas = preprocess.estimate_background(img).astype(np.uint8)  # SVG não leva o fundo
        for f in full:  # compõe todos os logos sobre o fundo estimado
            canvas = compare.render_svg(f.read_text(encoding="utf-8"), W, H, background=canvas)
        s = 900 / max(H, W)
        sheet = np.hstack([cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                           np.full((int(H * s), 10, 3), 128, np.uint8),
                           cv2.resize(canvas, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)])
        cv2.imwrite(str(dst / f"{name}_cmp.png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    summary[name] = entry
    print(f"{name}: {'ok' if entry['ok'] else 'ERRO'} {dt:.0f}s")
    print("   " + "\n   ".join(l for l in log.splitlines() if "->" in l or "modo=" in l or "Error" in l))
(dst / "bench.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
