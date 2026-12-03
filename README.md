# vetoriza

Pipeline de vetorização de logos (raster → SVG) pensado para ser orquestrado por IA:
toda a geometria vem de ferramentas (Potrace/OpenCV), e cada resultado é renderizado e
comparado com o original (SSIM, ΔE2000, IoU, mapa de diferenças).

## Instalação

```bash
pip install -r requirements.txt
```

Recomendado (≈15× mais rápido): baixe o [Potrace 1.16](https://potrace.sourceforge.net/#downloading)
e extraia em `tools/potrace/` (ou defina `POTRACE_EXE`). Sem ele, usa `potracer` (Python puro).
Opcional: `npx svgo` (Node) para otimizar os SVGs exportados.

## Uso

```bash
python -m vetoriza imagem.png -o output              # automático
python -m vetoriza imagem.png --groups "0;1,2"       # define quais partes formam cada logo
python -m vetoriza imagem.png --mode banded --soften 3 --keep-bg
```

Saída: um SVG por logo (`output/<nome>[_i].svg`, + `_all.svg`) e relatório em
`output/report/` (heatmap, render e métricas).

### Estratégias (classificação automática por parte)

| modo | quando | como |
|---|---|---|
| `gradient` | 1 cor ou 1 degradê explica a parte | contorno + preenchimento flat/linear/radial ajustado |
| `palette` | poucas cores chapadas (degradês vizinhos são fundidos) | uma camada por cor, partição sem frestas |
| `banded` | sombreados, fitas, linhas de brilho | facetas de tom nítidas + segmentos suaves dentro de cada faceta |

## Estrutura

```
vetoriza/
  preprocess.py  fundo, alpha suave, unmix de bordas, quantização
  segment.py     elementos, agrupamento de logos
  trace.py       Potrace sobre alpha superamostrado (bordas sub-pixel)
  gradient.py    ajuste de gradientes
  pipeline.py    estratégias (gradient / palette / banded / ...)
  svgbuild.py    montagem do SVG, recorte de viewBox, SVGO
  compare.py     render (resvg), métricas, heatmap
  cli.py         comando genérico
scripts/         receitas específicas e testes
```

Detalhes do fluxo de orquestração e lições aprendidas: [CLAUDE.md](CLAUDE.md).
