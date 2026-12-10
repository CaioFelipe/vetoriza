# vetoriza — how to vectorize a logo (guide for AI agents)

You have tools that turn a raster logo (PNG/JPG/WebP) into clean SVG. The tools do the
geometry; **your job is to choose parameters and verify the result visually**.

## Golden rule
**Never write or edit SVG path coordinates yourself.** All geometry must come from
`vectorize_logo`. If something is wrong, change parameters and run it again — do not
hand-patch `d="..."` attributes, do not draw shapes "by eye".

## Workflow
1. **`analyze_logo(image_path)`** (fast, a few seconds). Returns the detected *parts*
   (numbered), the strategy chosen for each part, the suggested grouping of parts into
   *logos*, and an annotated image. Look at the image:
   - Does each logo group make sense? (e.g. icon vs. wordmark should be separate logos
     when the user wants them separately; letters of one word must be in the same logo).
   - Is anything missing (very light parts) or is noise detected as a part?
2. **`vectorize_logo(image_path, ...)`** (20 s – 5 min). Pass `groups` if the automatic
   grouping was wrong. Returns one SVG per logo, metrics, warnings, and a side-by-side
   image (original | vector). **Look at the image.**
3. **`inspect_detail(image_path, svg_path, x, y, width, height)`** on the areas that
   matter: thin strokes, small text, gradient transitions, edges between colors.
   Defects such as seams, wobbly edges, color banding and lost details are only visible
   when zoomed (the tool zooms 4×). Metrics do NOT catch them.
4. **Iterate** only on what you saw wrong (see table below), then deliver the SVG files
   listed in the result (`files[].file`).

## Strategies (chosen automatically per part)
| mode | for | result |
|---|---|---|
| `gradient` | one solid color or one smooth gradient (text, wordmarks, mono icons) | 1 path + 1 fill, tiny file |
| `palette` | flat multicolor (≤ 12 colors): flat logos, badges, cartoon mascots | 1 layer per color; neighbouring colors that form a gradient are merged into a gradient fill |
| `banded` | shaded / 3D / ribbons / glossy highlights | clean gradient pieces + seamless 2D overlap-blended base + multi-tier feathered highlights & creases (uses SVG blur filters) |

## What to change when something looks wrong
| symptom | fix |
|---|---|
| icon and text came out in one SVG but should be separate (or vice versa) | `groups`, e.g. `"0;1,2"` = logo A is part 0, logo B is parts 1+2 |
| a word was split into letters / a detail became its own part | `groups` to join them, or larger `gap` |
| flat logo looks blotchy / shaded | `part_modes="0:palette"` |
| gradient became visible stripes / hard seam | `part_modes="0:banded"` (or `gradient` if it is one simple gradient) |
| shaded logo looks flat / lost highlights | `part_modes="0:banded"` |
| banded result looks blurry inside | lower `soften` (2); seams visible → raise `soften` (4) |
| need the background too (e.g. full app icon tile on a colored canvas) | `keep_background=true` |
| output must be cut / plotted / embroidered, or opened in tools without filter support | avoid `banded` (it uses `feGaussianBlur`); use `palette` |

## Quality criteria (per logo, from the result)
- `iou` ≥ 0.97 (shape coverage) and `de_mean` ≤ 5 (≤ 8 for shaded/3D) — ΔE2000 color error.
- AND a visual check of the comparison image and zoomed details. A good metric with a
  visible seam is a failure; fix it.

## Known limitations (tell the user instead of insisting)
- Neon glow / light effects, soft drop shadows, photos, photo-realistic textures: no good
  vector equivalent; the result will be approximate.
- `banded` output can be large (100–500 KB) and depends on blur filters.
- Very small text (< ~10 px high in the source) loses detail; ask for a larger source image.
- Best input: ≥ 800 px, sharp, plain or simple background. Upscaled/blurry JPEGs give softer shapes.

## Output
Each run writes to `output_dir` (default: `<image folder>/<image name>_vetoriza/`):
`<name>[_i].svg` per logo, `<name>_all.svg` when there are several logos, and
`report/` with heatmaps and a JSON summary. SVGs have a transparent background and a
tight viewBox (unless `keep_background`).
