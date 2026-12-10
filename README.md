<div align="center">

# vetoriza

**Raster logo → clean SVG, driven by your AI agent.**

The tools trace the geometry. The agent picks the parameters, looks at the result and iterates.

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-server-6E56CF)](https://modelcontextprotocol.io/)
[![Claude Code](https://img.shields.io/badge/Claude%20Code-plugin-D97757)](#claude-code)
[![Potrace](https://img.shields.io/badge/geometry-Potrace%20%2B%20OpenCV-2E6EE6)](https://potrace.sourceforge.net/)
[![License: MIT + Commons Clause](https://img.shields.io/badge/license-MIT%20%2B%20Commons%20Clause-555)](LICENSE.md)

<img src="docs/showcase.png" alt="Six logos, each shown as the original PNG next to the generated SVG: origami bird, fox mascot, gradient rings, coffee emblem, 3D ribbon V and a rocket in negative space" width="100%">

</div>

---

## Why

Ask a language model for an SVG of a logo and it draws path coordinates by eye: shapes wobble, colors drift, and details go missing. Classic auto-tracers have the opposite problem: they are precise but blind. A gradient becomes 40 stripes, a JPEG halo becomes an outline, and nobody checks the result.

**vetoriza splits the work.** [Potrace](https://potrace.sourceforge.net/) and OpenCV produce every curve, with sub-pixel edges. The agent decides how each part of the logo should be vectorized, then compares the render against the original (metrics, heatmaps, 4× zooms) until it passes.

<p align="center">
  <img src="docs/zoom.png" alt="4× zoom of the emblem lettering: pixelated PNG on the left, smooth SVG curves on the right" width="100%">
</p>

## How it works

```mermaid
flowchart LR
    A[logo.png] --> B["<b>analyze_logo</b><br/>parts · background · strategy"]
    B --> C["<b>vectorize_logo</b><br/>one SVG per logo"]
    C --> D["<b>inspect_detail</b><br/>4× zoom + ΔE heatmap"]
    D -- "seam, wobble,<br/>wrong grouping" --> C
    D -- "passes" --> E[logo.svg]
```

Each part of the image gets its own strategy, chosen automatically. The agent can override it.

| strategy | used for | output |
|---|---|---|
| **`gradient`** | solid color or one smooth gradient: wordmarks, mono icons | 1 path + 1 fitted flat/linear/radial fill, a few KB |
| **`palette`** | flat multicolor (≤ 12 colors): flat logos, badges, mascots | 1 layer per color, no gaps between layers; neighbouring colors with no edge between them merge into a gradient |
| **`banded`** | shaded, 3D, ribbons, glossy highlights | clean gradient pieces + seamless 2D overlap-blended base + multi-tier feathered highlights & creases |

Quality gate for every logo: **IoU ≥ 0.97** (shape) and **ΔE2000 ≤ 5** (color), plus a visual check of the zoomed render. A good metric with a visible seam still fails.

## Use it from any AI agent

vetoriza is an **[MCP](https://modelcontextprotocol.io/) server**. The usage guide is part of the server's instructions, so every agent that connects learns the workflow and rules: no `CLAUDE.md` or other repo file needed.

| tool | what it does | time |
|---|---|---|
| `analyze_logo` | finds the parts, picks a strategy for each and groups them into logos; returns an annotated image | seconds |
| `vectorize_logo` | writes one SVG per logo; returns metrics, warnings and an original \| vector image | 20 s – 5 min |
| `inspect_detail` | zooms into one region: original \| vector \| ΔE heatmap | seconds |

The full guide is also exposed as the resource `vetoriza://guide` ([vetoriza/AGENT_GUIDE.md](vetoriza/AGENT_GUIDE.md)).

### Before you start

- Install [**uv**](https://docs.astral.sh/uv/). `uvx` builds the environment on first run. Python ≥ 3.10 with pip also works.
- Optional: run the setup once. It installs the dependencies and downloads the official [potrace](https://potrace.sourceforge.net/) binary, so the first vectorization doesn't have to wait. Without it, both happen automatically on first use. Offline? `apt install potrace` / `brew install potrace`.
  ```bash
  uvx --from git+https://github.com/CaioFelipe/vetoriza vetoriza-setup
  ```
- Optional: Node.js, so `npx svgo` can shrink the SVGs.
- Raise your agent's MCP tool timeout to **≥ 600 s** wherever it can be changed.

<a id="claude-code"></a>
<details open>
<summary><b>Claude Code</b>: plugin (MCP server + skill)</summary>

```
/plugin marketplace add CaioFelipe/vetoriza
/plugin install vetoriza@vetoriza
```

On Claude Code 2.1.275+: `/plugin install vetoriza --marketplace CaioFelipe/vetoriza`.

MCP server only:

```bash
claude mcp add vetoriza -- uvx --from git+https://github.com/CaioFelipe/vetoriza vetoriza-mcp
```
</details>

<details>
<summary><b>Cursor · Windsurf · VS Code</b>: any client with <code>mcpServers</code> JSON</summary>

In `.cursor/mcp.json`, `~/.codeium/windsurf/mcp_config.json` or the equivalent file:

```json
{
  "mcpServers": {
    "vetoriza": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/CaioFelipe/vetoriza", "vetoriza-mcp"]
    }
  }
}
```
</details>

<details>
<summary><b>Gemini CLI</b></summary>

`~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "vetoriza": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/CaioFelipe/vetoriza", "vetoriza-mcp"],
      "timeout": 600000
    }
  }
}
```
</details>

<details>
<summary><b>Codex</b></summary>

`~/.codex/config.toml`:

```toml
[mcp_servers.vetoriza]
command = "uvx"
args = ["--from", "git+https://github.com/CaioFelipe/vetoriza", "vetoriza-mcp"]
tool_timeout_sec = 600
```
</details>

<details>
<summary><b>pip</b>, without uv</summary>

```bash
pip install git+https://github.com/CaioFelipe/vetoriza
# MCP server command: vetoriza-mcp
```
</details>

Then just ask: *"vectorize ~/Downloads/logo.png"*.

## Command line

The same pipeline works without an agent (or for agents without MCP: point them to [AGENT_GUIDE.md](vetoriza/AGENT_GUIDE.md)).

```bash
vetoriza logo.png -o out                                  # fully automatic
vetoriza logo.png -o out --groups "0;1,2"                 # logo A = part 0, logo B = parts 1+2
vetoriza logo.png -o out --part-mode "0:palette" --soften 3 --keep-bg
```

The output is `out/<name>[_i].svg` per logo, `<name>_all.svg` when there are several, and `out/report/` with heatmaps, renders and a JSON summary. Each SVG has a transparent background and a tight viewBox.

## Good to know

| | |
|---|---|
| ✅ **Works well** | flat and multicolor logos, gradients, line art, wordmarks, mascots, emblems, negative space, 3D ribbons |
| ⚠️ **Approximate** | neon glow and light effects, soft drop shadows, photo-like textures: they have no clean vector equivalent |
| 📦 **Heavier files** | `banded` output can reach 100–500 KB and relies on SVG blur filters. Use `palette` for cutting, plotting or embroidery |
| 🖼️ **Best input** | ≥ 800 px, sharp, plain background. Text smaller than ~10 px loses detail |

## Development

```
vetoriza/
  preprocess.py   background, soft alpha, color unmixing, quantization
  segment.py      parts, logo grouping, bands
  trace.py        Potrace over supersampled soft alpha (sub-pixel edges)
  gradient.py     flat / linear / radial fill fitting
  pipeline.py     strategies: gradient, palette, banded
  svgbuild.py     SVG assembly, clipPaths, viewBox cropping, SVGO
  compare.py      rendering (resvg), SSIM / ΔE2000 / IoU, heatmaps
  cli.py          the `vetoriza` command
  mcp_server.py   the MCP server
```

- **Test set:** `input/bench/` holds 10 logo styles. `python scripts/bench.py input/bench work/bench` writes original | vector sheets.
- **README images:** `python scripts/readme_images.py` regenerates them.
- **Internals:** [AGENTS.md](AGENTS.md) covers the pipeline design, the strategies and the lessons learned along the way.

## License

[MIT with the Commons Clause](LICENSE.md).

- ✅ **Allowed:** using vetoriza for any purpose, including paid client work. Vectorize logos for
  your clients and charge for it; the SVGs you create are yours. You can also modify it and
  share it for free.
- 🚫 **Not allowed:** selling vetoriza itself. That covers copies, modified versions, products
  built on it, and a paid hosted service or API where people vectorize their own images.

For anything else, including a commercial license,
[open an issue](https://github.com/CaioFelipe/vetoriza/issues).

Third-party components keep their own licenses. [potrace](https://potrace.sourceforge.net/)
(GPL) is not bundled: it is downloaded from its official site and runs as a separate program.
