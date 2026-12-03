---
name: vectorize-logo
description: Convert a raster logo or icon (PNG, JPG, WebP) into a clean SVG vector. Use when the user asks to vectorize, trace, redraw as vector, or convert a logo/icon/emblem image to SVG.
---

# Vectorize a logo

Use the `vetoriza` MCP tools. Never write SVG path coordinates yourself: all geometry
comes from `vectorize_logo`; you choose parameters and verify.

1. `analyze_logo(image_path)` — look at the annotated image: are the parts grouped into
   the right logos (e.g. icon vs. wordmark)? Note the part numbers.
2. `vectorize_logo(image_path, groups=..., part_modes=...)` — look at the side-by-side
   image and the `warnings`.
3. `inspect_detail(image_path, svg_path, x, y, width, height)` on thin strokes, small
   text and color transitions. Seams and wobbly edges only show when zoomed.
4. Iterate on parameters only for what you saw wrong; then give the user the SVG paths.

The full guide (strategies, what to change for each symptom, quality criteria, known
limitations) is in the server instructions and in the MCP resource `vetoriza://guide`.
If the tools report that potrace is missing, run `uvx --from <plugin dir> vetoriza-setup`
(or `vetoriza-setup` when installed with pip) once.
