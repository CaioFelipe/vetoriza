# vetoriza

Raster logo (PNG/JPG/WebP) → clean SVG, built for **AI agents**. The geometry comes from
tools (Potrace + OpenCV); the agent picks parameters and checks the rendered result
against the original (metrics, heatmap, zoomed comparisons).

It ships as an **MCP server**, so any MCP-capable agent can use it: Claude Code, Cursor,
Codex, Gemini CLI, Windsurf, VS Code Copilot and others. The usage guide is built into the
server's instructions, so the agent gets the workflow and rules without reading any file
from this repo.

| tool | what it does |
|---|---|
| `analyze_logo` | detects the parts, the strategy for each part and the grouping into logos; returns an annotated image (a few seconds) |
| `vectorize_logo` | writes one SVG per logo; returns metrics, warnings and an original \| vector image |
| `inspect_detail` | 4× zoom of one region: original \| vector \| ΔE heatmap |

Resource `vetoriza://guide` holds the full guide ([vetoriza/AGENT_GUIDE.md](vetoriza/AGENT_GUIDE.md)).

## Requirements
- [uv](https://docs.astral.sh/uv/), recommended: `uvx` creates the environment automatically. Or Python ≥ 3.10 with pip.
- Optional: Node.js (`npx svgo`) to make the SVGs smaller.
- Recommended: run **`vetoriza-setup` once**. It downloads the official potrace binary, which is
  ~15× faster than the pure-Python fallback (or use `apt install potrace` / `brew install potrace`).

```bash
uvx --from git+https://github.com/CaioFelipe/vetoriza vetoriza-setup   # warms the cache and installs potrace
```

> The repository is private: `git+https` uses your git credentials. Or clone it and use the
> local path in place of `git+https://...` (`uvx --from /path/to/vetoriza ...`).

## Installing in your agent

Vectorizing takes 20 s to 5 min per image. Wherever the agent lets you, **raise the MCP tool
timeout to ≥ 600 s**.

### Claude Code: plugin (MCP + skill)
```
/plugin marketplace add CaioFelipe/vetoriza
/plugin install vetoriza@vetoriza
```
On Claude Code 2.1.275 or later it also works in one step: `/plugin install vetoriza --marketplace CaioFelipe/vetoriza`.

### Claude Code: MCP only
```bash
claude mcp add vetoriza -- uvx --from git+https://github.com/CaioFelipe/vetoriza vetoriza-mcp
```

### Cursor / Windsurf / VS Code / any client that uses `mcpServers` JSON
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

### Gemini CLI (`~/.gemini/settings.json`)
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

### Codex (`~/.codex/config.toml`)
```toml
[mcp_servers.vetoriza]
command = "uvx"
args = ["--from", "git+https://github.com/CaioFelipe/vetoriza", "vetoriza-mcp"]
tool_timeout_sec = 600
```

### With pip, without uv
```bash
pip install git+https://github.com/CaioFelipe/vetoriza
vetoriza-setup
# MCP server command: vetoriza-mcp
```

### Agents without MCP (terminal only)
They can use the CLI directly. Point the agent at [vetoriza/AGENT_GUIDE.md](vetoriza/AGENT_GUIDE.md):
```bash
vetoriza logo.png -o out                       # automatic
vetoriza logo.png -o out --groups "0;1,2"      # which parts form each logo
vetoriza logo.png -o out --part-mode "0:palette" --soften 3 --keep-bg
```

## Strategies (chosen automatically per part)
| mode | when | how |
|---|---|---|
| `gradient` | one color or one gradient explains the part | outline + fitted flat/linear/radial fill |
| `palette` | flat colors (≤ 12); neighbouring colors without an edge between them are merged into a gradient | one layer per color, a partition with no gaps |
| `banded` | shading, ribbons, highlight lines | sharp tone facets + soft segments inside each facet |

## Test set
`input/bench/` holds 10 logo styles (flat, multicolor, gradient, 3D ribbon, line art, serif,
mascot, emblem, negative space, app icon). To rerun them and get original | vector sheets:
```bash
python scripts/bench.py input/bench work/bench
```

## Development
Pipeline structure, implemented strategies and lessons learned: [AGENTS.md](AGENTS.md).
