"""Gera docs/showcase.png e docs/zoom.png do README a partir de `scripts/bench.py input/bench work/bench`.

    python scripts/readme_images.py
"""
import os, re, sys, cv2, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, ".")
from vetoriza import compare


def F(s, b=False):
    cands = (
        ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if b else
        ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in cands:
        if os.path.isfile(p):
            return ImageFont.truetype(p, s)
    return ImageFont.load_default()


INK, MUTE, LINE = (24, 28, 38), (110, 116, 130), (226, 229, 235)

# ---------- showcase grid
names = ["02_flat_multicolor", "07_mascot", "03_gradient", "08_badge_emblem", "04_ribbon_3d", "09_negative_space"]
labels = ["Flat multicolor", "Mascot", "Gradient", "Emblem", "3D ribbon", "Negative space"]
T, G, PADX, HEAD = 300, 14, 40, 44
cols, rows = 3, 2
pw = 2 * T + 2
W = PADX * 2 + cols * pw + (cols - 1) * 36
H = 40 + rows * (T + HEAD + 30)
sheet = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(sheet)
for k, (n, lab) in enumerate(zip(names, labels)):
    c = cv2.cvtColor(cv2.imread(f"work/bench/{n}_cmp.png"), cv2.COLOR_BGR2RGB)
    a, b = c[:, :900], c[:, 910:]
    x = PADX + (k % cols) * (pw + 36); y = 30 + (k // cols) * (T + HEAD + 30)
    d.text((x, y + 4), lab, font=F(20, True), fill=INK)
    d.text((x + pw - 52, y + 8), "PNG", font=F(14, True), fill=MUTE, anchor="ra")
    d.text((x + pw - 46, y + 8), "→ SVG", font=F(14, True), fill=(46, 110, 230))
    for j, im in enumerate((a, b)):
        t = Image.fromarray(im).resize((T, T), Image.LANCZOS)
        sheet.paste(t, (x + j * (T + 2), y + HEAD))
    d.line([(x + T, y + HEAD), (x + T, y + HEAD + T)], fill=LINE, width=2)
    d.rounded_rectangle([x - 1, y + HEAD - 1, x + pw, y + HEAD + T], 10, outline=LINE, width=2)
sheet.save("docs/showcase.png", optimize=True)

# ---------- zoom: raster vs vector
x0, y0, w, h, name = 470, 110, 220, 130, "08_badge_emblem"
img = cv2.cvtColor(cv2.imread(f"input/bench/{name}.png"), cv2.COLOR_BGR2RGB)
z = 1000 // w
crop = cv2.resize(img[y0:y0+h, x0:x0+w], None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
svg_p = Path(f"work/bench/{name}/report/{name}_all_raw.svg")
if not svg_p.exists():
    svg_p = Path(f"work/bench/{name}/report/{name}_full.svg")
svg = svg_p.read_text(encoding="utf-8")
m = re.search(r"<svg\b[^>]*>", svg)
tag = re.sub(r'\s(width|height|viewBox)="[^"]*"', "", m.group(0))[:-1] + f' width="{w*z}" height="{h*z}" viewBox="{x0} {y0} {w} {h}">'
vec = compare.render_svg(svg[:m.start()] + tag + svg[m.end():], w * z, h * z)
gap, top = 24, 64
out = Image.new("RGB", (2 * w * z + gap + 80, h * z + top + 40), "white"); d = ImageDraw.Draw(out)
for j, (im, t) in enumerate(((crop, f"PNG  ·  zoom {z}×"), (vec, f"SVG  ·  zoom {z}×"))):
    xx = 40 + j * (w * z + gap)
    d.text((xx, 18), t, font=F(26, True), fill=INK if j else MUTE)
    out.paste(Image.fromarray(im), (xx, top))
    d.rectangle([xx - 1, top - 1, xx + w * z, top + h * z], outline=LINE, width=2)
out.save("docs/zoom.png", optimize=True)
