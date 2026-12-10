# vetoriza — pipeline de vetorização orquestrado por IA

> Este arquivo é para agentes que **desenvolvem** este repositório. Para **usar** a
> ferramenta, o guia é [vetoriza/AGENT_GUIDE.md](vetoriza/AGENT_GUIDE.md) — entregue
> automaticamente pelo servidor MCP (`vetoriza-mcp`) a qualquer agente.

## Distribuição (plugin / MCP)
- `vetoriza/mcp_server.py` — servidor MCP (stdio): `analyze_logo`, `vectorize_logo`,
  `inspect_detail`; `instructions` = AGENT_GUIDE.md; recurso `vetoriza://guide`.
  stdout é o canal do protocolo: **nada pode dar print em stdout** durante uma chamada
  (o servidor redireciona para stderr). Compatível com SDK mcp 1.x (FastMCP) e 2.x (MCPServer).
- `pyproject.toml` — `pip install` cria `vetoriza`, `vetoriza-mcp`, `vetoriza-setup`.
- `.claude-plugin/` (plugin.json + marketplace.json) + `skills/vectorize-logo/` — plugin Claude Code.
- Ao mudar o comportamento das ferramentas, atualizar AGENT_GUIDE.md (é o que os agentes leem).

## Uso rápido (comando genérico)
```
python -m vetoriza IMAGEM -o output            # auto: detecta partes, agrupa em logos, escolhe estratégia
python -m vetoriza IMAGEM --groups "0;1,2"     # define os logos manualmente (índices das partes)
python -m vetoriza IMAGEM --mode banded --soften 3 --keep-bg
```
Saída: `output/<nome>[_i].svg` por logo (+ `_all.svg`), relatório em `output/report/`
(`*_heatmap.png`, `*_render.png`, `*_summary.json`). **Sempre olhar o heatmap e um render
ampliado** antes de entregar; ajustar `--groups`/`--mode`/`--soften` se preciso.
Classificação automática por parte: `gradient` (rmse de 1 gradiente ≤ 7) → `palette`
(≤ 6 cores chapadas explicam) → `banded` (sombreado/fitas).

Regra de ouro: **a IA nunca escreve coordenadas de path "de cabeça"**. Toda geometria vem de
ferramentas (Potrace/VTracer/OpenCV). A IA decide estratégia, parâmetros e verifica o resultado
renderizado contra o original, iterando até passar nos critérios de qualidade.

## Estrutura

```
vetoriza/
  preprocess.py  fundo, alpha suave, upscale, denoise, unmix de bordas, quantização de cores
  segment.py     separa elementos (ícone, wordmark, tagline) e bandas de linha
  trace.py       Potrace sobre alpha suave superamostrado (bordas sub-pixel), VTracer p/ cor
  gradient.py    ajuste de gradiente linear/radial/flat por região (cores reais, não chutadas)
  svgbuild.py    montagem do SVG (gradientes, clipPaths, camadas), recorte de viewBox, SVGO
  compare.py     renderiza (resvg), métricas (SSIM, ΔE2000, IoU) e mapa de diferenças
recipes/         estratégias por tipo de logo (scripts que combinam os módulos)
input/  work/  output/
```

## Fluxo de orquestração

1. **Analisar** — olhar a imagem (crop ampliado), detectar elementos com `segment.find_elements`.
   Classificar cada elemento:
   - *chapado mono* → `trace_soft_alpha` + cor única
   - *chapado multicolor* → `quantize` + `clean_labels` + traçar cada rótulo (camadas empilhadas)
   - *gradiente* → contorno por alpha + `gradient.fit_best` por região
   - *sombreado/3D (fitas, dobras)* → contorno por alpha + regiões de luminância
     (quantização) cada uma com gradiente próprio, empilhadas sobre uma base que cobre o
     contorno inteiro (evita frestas entre camadas)
   - *texto* → traçar normalmente; se a fonte for identificável, pode-se substituir por glifos reais
2. **Traçar** sempre em alta resolução (upsample do alpha ×4–×8 antes do threshold) e emitir
   coordenadas no espaço da imagem original.
3. **Verificar** com `compare.report` no recorte do elemento. Critérios mínimos:
   IoU ≥ 0.97, ΔE médio ≤ 5 (≤ 8 para sombreados complexos), e **olhar o heatmap**.
4. **Iterar** só no que o heatmap mostrar errado (parâmetro de alpha, nº de cores, nº de stops).
5. **Exportar** cada logo separado com `crop_viewbox` + `optimize_svgo` em `output/`.

## Estratégias implementadas (`vetoriza/pipeline.py`)
- `add_flat_or_gradient` — contorno + 1 preenchimento (flat/linear/radial ajustado). Texto, wordmarks.
- `add_segmented` — sombreados/3D: contorno nítido (clipPath) + base com gradiente geral +
  regiões delimitadas por arestas reais (SLIC + fusão hierárquica por força de aresta,
  `merge_thresh` ~0.12), subdivididas recursivamente (k-means Lab+posição) até rmse ≤ `max_rmse`;
  `soften` aplica feGaussianBlur só no interior (1.0–2.0) para costuras invisíveis.
- **`add_banded` — PADRÃO para sombreados/fitas/3D com brilho e reflexo.** Separa componentes
  conexos (1 gradiente limpo quando `rmse <= 4.5`) e sobreposições limpas de gradientes distintos
  (`_try_clean_gradient_split`, sem serrilhado de SLIC nem cortes Otsu em degradês suaves).
  Para superfícies 3D/sombreadas: base contínua por patches Voronoi 2D com ajuste sobreposto
  (`_fit_overlap_gradient`, continuidade C0) + `feGaussianBlur` proporcional ao espaçamento,
  seguida por 3 níveis de brilho/reflexo especular e vincos escuros por resíduo exato via `resvg`
  (`_add_residual_highlights`, preenchidos com a cor/gradiente real e feather proporcional à largura).
- `add_palette` — logos chapados multicor: uma camada por cor, partição completa.
- `add_structured(mode="sweep")` — fitas sem linhas de brilho (tudo suave). Peças por arestas
  (`object_thresh` 0.2) → cada peça cortada em segmentos ao longo do esqueleto
  (`split_along_stroke`, ~1.3× a largura do traço) → partição completa + margem
  (`partition_fill`) → gradiente linear por segmento → `soften` 3–3.5 no interior.
  Resultado: cor uniforme que corre ao longo da fita.
- `add_segmented` — superpixels finos + subdivisão: fiel nas métricas, mas aspecto de "guache".
- `add_shaded` — versão antiga por quantização k-means (gera "camuflagem"; evitar em degradês).

## Lições (não repetir)
- **IDs únicos**: path e gradiente nunca com o mesmo id (`-p{i}` vs `-g{i}`) — senão `url(#id)`
  resolve para o path e a região fica transparente (sintoma: cores "lavadas", só a base aparece).
- **Bordas**: sempre `smooth≈0.9` (sigma em px originais) + `opttolerance 0.5`, `alphamax 1.1`
  no `trace_soft_alpha`; sem isso, degraus de pixel/ruído JPEG viram ondulações no vetor.
- Inspecionar o SVG renderizado **ampliado 4×**, não só no tamanho original — os defeitos de
  vetor (ondulação, costuras) só aparecem ampliando; as métricas não os pegam.
- `find_elements(gap=14)` nesta escala; gap pequeno quebra texto espaçado em letras.
- Potrace (potracer, Python puro) é o gargalo de tempo (~1 min por elemento complexo).

- **Métrica ≠ aparência**: reduzir ΔE pode piorar o visual (guache, facetas). Decidir olhando
  o render ampliado lado a lado com o original (`work/cmp_*.png`).
- **Otimização conjunta** (`optimize.py`, torch): ganha pouco e deixa segmentos facetados,
  porque não penaliza saltos entre vizinhos. Usar só com regularização entre vizinhos (TODO).
- Regiões nunca podem deixar frestas: usar `partition_fill` e ajustar cor só com pixels
  internos (`reg & full & alpha>0.9`) — a margem externa traz o fundo escuro para o ajuste.
- Brilhos por resíduo (`details.py`) viram rabiscos; brilhos devem vir de GEOMETRIA
  (facetas de tom com fronteira lisa), não de limiar de resíduo.
- Decidir tons/facetas só com pixels internos: a franja antisserrilhada da borda é mais
  escura e vira uma "faceta-contorno" (halo em volta da forma).
- Agrupamento de logos: `segment.group_logos` corta no maior salto de distância entre partes.
- **Fundo**: `estimate_background("auto")` usa cor constante se a borda for uniforme; o
  polinômio só serve quando o fundo envolve tudo — num ícone de app (fundo só numa moldura
  fina) ele extrapola e inventa uma "mancha" no meio (buraco no ladrilho, partes falsas nos cantos).
- **Paleta x degradê**: a quantização parte um degradê em 2 cores chapadas com costura;
  `merge_gradient_regions` funde rótulos vizinhos cuja união é 1 gradiente (rmse ≤ 5, só
  pixels erodidos 2px). Atenção: `fit_best(tol=)` é tolerância RELATIVA ao melhor ajuste.
- **Chapado x degradê (classify/palette_fit)**: critério = mediana do erro por pixel (rms por
  canal) ≤ 2.2 — chapados ficam < 2, degradês nunca < ~3. Depois de achar k, continuar
  subindo k enquanto a mediana cair > 25% (2 tons vizinhos parecidos no mesmo cluster).
  Paleta tem prioridade sobre "1 degradê médio" (rmse > 3.5).
- **Fundir cores em degradê só sem aresta**: força de aresta na fronteira / ΔE entre as cores;
  faceta ≥ 0.23, degradê ~0.12 (corte 0.18). Limiar absoluto não separa.
- **Buracos fechados com cor ≠ fundo são frente** (creme de mascote sobre branco):
  `fill_enclosed`, limiar ΔE fixo 6 (o `low` do alpha é inflado pelos próprios pixels claros).
- Partes minúsculas (< 3% da área) não viram logo próprio (pontos "•" de emblema).
- Banco de testes: `python scripts/bench.py input/bench work/bench` (10 estilos de logo).
- Traçado: binário oficial do potrace 1.16 (`tools/potrace/`, `~/.vetoriza/potrace`, PATH ou `$POTRACE_EXE`); baixado sozinho no 1º uso (`ensure_potrace`). potracer (GPL, ~15× mais lento) é só extra opcional `[pure-python]`: não pode ser dependência obrigatória (GPL não admite a restrição de venda da Commons Clause).

