# Reproducing manuscript figures

## Editable schematics

Open the [Figure 1 template](../artwork/Figure1_template.drawio) or [Figure 2](../artwork/Figure2.drawio) in a local diagrams.net editor. Export the entire page to PDF at original scale with the page background enabled. The reference diagram labels use Arial. Fonts and the editor are separate installations.

Figure 1 preserves the six-label illustrative example and the original panel geometry. The placeholder on the left identifies the omitted photograph. The right panel illustrates exact-set scores of one and zero. These are examples, independent of the frozen model outputs. The original photographic panel is unavailable from this package. Figure 2 contains the editable vector schematic used in the manuscript. Export appearance depends on the editor and fonts.

## Reproducing Figures 3 and 4

Run these commands from the repository root with the dependencies in [requirements.txt](../requirements.txt). Both quantitative figures use the packaged [aggregate results](../results/) and require no model weights, CODEBRIM images or GPU.

```sh
python -m analysis.figure3 --out outputs/figures
python -m analysis.figure4 --out outputs/figures
```

Each command writes a 166 mm wide vector PDF and a 600 dpi PNG rendered from that PDF. Add `--svg` for an editable vector copy. Running a command again replaces that figure's files in the destination.

## Figure 3 · Relations and edge activity

The edge table [phase2a_all_edges_5seed_summary.csv](../results/phase2a_all_edges_5seed_summary.csv) orders labels by target row and source column. Panels (a–c) show the off-diagonal training prior, its row-normalized form with self-loops, and the mean effective adjacency on validation patches. Panel (d) combines this table with the selected checkpoints' [bounded gates](../results/task_b_gate_summary.csv).

Each edge has 616 validation patches × 5 seeds = 3,080 observations. The script recovers integer activity counts by rounding the reported positive fraction times 3,080 and checks the complementary clipped fraction. It shows six directions separately and pools the remaining 14 positive-prior and 10 background directions within their respective groups.

## Figure 4 · Frozen interventions and independent training

The renderer calls [the table builder](../analysis/tables.py) directly. No manual transcription or intermediate table export is needed.

| Panel | Table | Plotted quantities |
| --- | --- | --- |
| (a) | S3.3, S3.6 | Frozen PriorBridge, five contrasts in exact-set accuracy. A − C is the primary test contrast. Condition C averages the metrics over five fixed derangements within each seed. |
| (b) | 4, S2.2 | Independently trained PriorBridge minus LSR, matched by seed number. |
| (c) | S4.1, S4.2 | Test F1 and average precision by label, five-seed mean ± one sample SD. |
| (d) | S8 | Mean number of test patches correctly classified by just one model, by true label count and overall. |

Panels (a) and (b) answer different questions and use different vertical scales. Both report percentage points with 95% paired *t* intervals over five training seeds. The plot uses the reported interval endpoints and checks them against the displayed seed differences with a tolerance for rounding. The total in (d) gives a net 1.2 patches per run, or 0.190 percentage points over 632 patches, matching the test mean in (b).

## Rendering

The reference figures use Liberation Sans. If needed, add `--font-dir` followed by a directory containing its locally installed TTF files. The renderer searches for Liberation Sans, Arial, then Matplotlib's DejaVu Sans. It reduces label size for the wider DejaVu Sans fallback. Editable SVG text also requires the chosen font on the viewing device.

[Figure styles](../analysis/figure_style.json) preserve the manuscript colors. OpenAI Codex (GPT-6) assisted with the plotting code. The package contains no font files. The reference rendering was checked on Windows using Matplotlib 3.10.8 and pypdfium2 5.13.0 with Liberation Sans. Fonts and rasterizer versions can affect the appearance. The [figure tests](../tests/test_figures.py) check numeric inputs, panel orientation and file exports.
