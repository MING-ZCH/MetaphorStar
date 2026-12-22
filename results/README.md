# MetaphorStar results

These CSV files contain the aggregate results reported in the [ICLR 2027 paper (arXiv v2)](https://arxiv.org/abs/2602.10575v2). The [project page](https://metaphorstar.github.io/#experiments) and this repository use the same data.

| Experiment | Data | Paper | Figure |
| --- | --- | --- | --- |
| Main comparison, 32 baselines and five trained models | [CSV](metaphorbench.csv) | [Table 5](https://arxiv.org/pdf/2602.10575v2#page=6) and [Table 20](https://arxiv.org/pdf/2602.10575v2#page=25) | [All models](../assets/Main_results.png) · [Scaling](../assets/Model_Scaling.png) · [Backbones](../assets/Different_Architecture.png) |
| 1,236 held-out entries, 12,165 statements | [CSV](held-out.csv) | [Table 7](https://arxiv.org/pdf/2602.10575v2#page=7) | [Switch metrics](https://metaphorstar.github.io/#held-out) |
| GoFigure, CII-Bench and image controls | [CSV](external.csv) | [Figure 4](https://arxiv.org/pdf/2602.10575v2#page=9) | [Transfer](../assets/external-transfer.png) |
| General visual tasks | [CSV](visual-benchmarks.csv) | [Table 6](https://arxiv.org/pdf/2602.10575v2#page=7) | [All metrics](../assets/General_results.png) |
| Training set size, 7B | [CSV](data-scaling.csv) | [Table 10](https://arxiv.org/pdf/2602.10575v2#page=10) | [Training size](../assets/Data_Scaling.png) |
| Training strategies, 7B | [CSV](training-strategies.csv) | [Table 11](https://arxiv.org/pdf/2602.10575v2#page=10) and [Section 6.6](https://arxiv.org/pdf/2602.10575v2#page=12) | [Comparison](../assets/Different_Training_Strategy.png) · [Entropy curve](../assets/MetaphorStar-Fig6.pdf) |

[All 21 tables as JSON](tables.json) · [Table 6 with the reported changes](visual-reported.csv) · [Exact McNemar bounds](significance.csv)

## Reading the numbers

- Percentage columns use 0–100. Strict TFQ requires all statements in one entry to be correct. Per-proposition accuracy gives each statement equal weight. MCQ is six-way accuracy. OSQ is a score from 1 to 5.
- The main models use MetaphorQA-Lite (984 statements). The 84% strict result in the 7B scaling experiment uses 13,607 statements. See [the split table](../assets/TFQ_Data_Bench.png).
- The ten reasoning scores come from nine benchmarks because ZeroBench reports main and sub-questions separately. The average rows preserve the rounding in Table 6. Compare base and trained models under the same evaluation settings.
- The final two rows of the training strategy comparison isolate the effect of supervised warmup before RL. The entropy values are reported in Section 6.6.

The 32B strict score on the larger test goes from 52.3% to 76.1%. Table 7 reports a gain of 23.7 percentage points. Use the reported changes in Tables 6 and 7 when rounded endpoints differ.

## Figures and tables

[Browse by number](https://metaphorstar.github.io/figures.html) · [All 29 as a bookmarked PDF](../assets/MetaphorStar-Figures-and-Tables.pdf)

The numbering follows [arXiv v2](https://arxiv.org/abs/2602.10575v2). The comic in Figures 1 and 2 is by Rémi Lascault. Figure 6 preserves the [original training trace](../assets/policy-entropy.jpg). Each token map in Figure 7 retains its own color scale. Figures 3, 4 and 5 are drawn from the corresponding scores above.

### Figures

| No. | View | Files | Source |
| ---: | --- | --- | --- |
| 1 | [From perception to implication](https://metaphorstar.github.io/figures.html#fig1) | [PDF](../assets/MetaphorStar-Fig1.pdf) · [4K PNG](../assets/Teaser.png) | [p. 2](https://arxiv.org/pdf/2602.10575v2#page=2) |
| 2 | [How MetaphorGRPO works](https://metaphorstar.github.io/figures.html#fig2) | [PDF](../assets/MetaphorStar-Fig2.pdf) · [4K PNG](../assets/MetaphorStar-Fig2.png) | [p. 4](https://arxiv.org/pdf/2602.10575v2#page=4) |
| 3 | [MetaphorGRPO on five backbones](https://metaphorstar.github.io/figures.html#fig3) | [PDF](../assets/MetaphorStar-Fig3.pdf) · [4K PNG](../assets/Different_Architecture.png) | [p. 8](https://arxiv.org/pdf/2602.10575v2#page=8) |
| 4 | [Transfer beyond II-Bench](https://metaphorstar.github.io/figures.html#fig4) | [PDF](../assets/MetaphorStar-Fig4.pdf) · [4K PNG](../assets/external-transfer.png) | [p. 9](https://arxiv.org/pdf/2602.10575v2#page=9) |
| 5 | [Model size and question format](https://metaphorstar.github.io/figures.html#fig5) | [PDF](../assets/MetaphorStar-Fig5.pdf) · [4K PNG](../assets/Model_Scaling.png) | [p. 11](https://arxiv.org/pdf/2602.10575v2#page=11) |
| 6 | [Policy entropy during training](https://metaphorstar.github.io/figures.html#fig6) | [PDF](../assets/MetaphorStar-Fig6.pdf) · [4K PNG](../assets/MetaphorStar-Fig6.png) | [p. 11](https://arxiv.org/pdf/2602.10575v2#page=11) |
| 7 | [Token entropy across question formats](https://metaphorstar.github.io/figures.html#fig7) | [PDF](../assets/MetaphorStar-Fig7.pdf) · [4K PNG](../assets/MetaphorStar-Fig7.png) | [p. 13](https://arxiv.org/pdf/2602.10575v2#page=13) |
| 8 | [How open responses are scored](https://metaphorstar.github.io/figures.html#fig8) | [PDF](../assets/MetaphorStar-Fig8.pdf) · [4K PNG](../assets/MetaphorStar-Fig8.png) | [p. 23](https://arxiv.org/pdf/2602.10575v2#page=23) |

### Tables

| No. | View | Files | Source |
| ---: | --- | --- | --- |
| 1 | [Training signals for visual metaphor interpretation](https://metaphorstar.github.io/figures.html#tab1) | [PDF](../assets/tables/MetaphorStar-Table01.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table01.png) | [p. 4](https://arxiv.org/pdf/2602.10575v2#page=4) |
| 2 | [MetaphorQA training splits and MetaphorBench evaluation pools](https://metaphorstar.github.io/figures.html#tab2) | [PDF](../assets/tables/MetaphorStar-Table02.pdf) · [4K PNG](../assets/TFQ_Data_Bench.png) | [p. 5](https://arxiv.org/pdf/2602.10575v2#page=5) |
| 3 | [Examples from three MetaphorQA images](https://metaphorstar.github.io/figures.html#tab3) | [PDF](../assets/tables/MetaphorStar-Table03.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table03.png) | [p. 5](https://arxiv.org/pdf/2602.10575v2#page=5) |
| 4 | [MetaphorGRPO training template](https://metaphorstar.github.io/figures.html#tab4) | [PDF](../assets/tables/MetaphorStar-Table04.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table04.png) | [p. 5](https://arxiv.org/pdf/2602.10575v2#page=5) |
| 5 | [MetaphorBench and High-Level Bench-EN](https://metaphorstar.github.io/figures.html#tab5) | [PDF](../assets/tables/MetaphorStar-Table05.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table05.png) | [p. 6](https://arxiv.org/pdf/2602.10575v2#page=6) |
| 6 | [Transfer to visual reasoning and understanding](https://metaphorstar.github.io/figures.html#tab6) | [PDF](../assets/tables/MetaphorStar-Table06.pdf) · [4K PNG](../assets/General_results.png) | [p. 7](https://arxiv.org/pdf/2602.10575v2#page=7) |
| 7 | [Strict and per-question accuracy on the larger test set](https://metaphorstar.github.io/figures.html#tab7) | [PDF](../assets/tables/MetaphorStar-Table07.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table07.png) | [p. 7](https://arxiv.org/pdf/2602.10575v2#page=7) |
| 8 | [Image controls on 1,236 held-out entries](https://metaphorstar.github.io/figures.html#tab8) | [PDF](../assets/tables/MetaphorStar-Table08.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table08.png) | [p. 8](https://arxiv.org/pdf/2602.10575v2#page=8) |
| 9 | [Prompt and image-free training controls at 7B](https://metaphorstar.github.io/figures.html#tab9) | [PDF](../assets/tables/MetaphorStar-Table09.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table09.png) | [p. 9](https://arxiv.org/pdf/2602.10575v2#page=9) |
| 10 | [Training set size and reward weight at 7B](https://metaphorstar.github.io/figures.html#tab10) | [PDF](../assets/tables/MetaphorStar-Table10.pdf) · [4K PNG](../assets/Data_Scaling.png) | [p. 10](https://arxiv.org/pdf/2602.10575v2#page=10) |
| 11 | [Prompting, supervised warmup and direct RL](https://metaphorstar.github.io/figures.html#tab11) | [PDF](../assets/tables/MetaphorStar-Table11.pdf) · [4K PNG](../assets/Different_Training_Strategy.png) | [p. 10](https://arxiv.org/pdf/2602.10575v2#page=10) |
| 12 | [TFQ and MCQ rewards with matched training updates](https://metaphorstar.github.io/figures.html#tab12) | [PDF](../assets/tables/MetaphorStar-Table12.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table12.png) | [p. 11](https://arxiv.org/pdf/2602.10575v2#page=11) |
| 13 | [Chain-of-thought prompting on proprietary models](https://metaphorstar.github.io/figures.html#tab13) | [PDF](../assets/tables/MetaphorStar-Table13.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table13.png) | [p. 12](https://arxiv.org/pdf/2602.10575v2#page=12) |
| 14 | [SFT schedule, learning rate and entropy bonus](https://metaphorstar.github.io/figures.html#tab14) | [PDF](../assets/tables/MetaphorStar-Table14.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table14.png) | [p. 12](https://arxiv.org/pdf/2602.10575v2#page=12) |
| 15 | [Image domains, formats and sentiment](https://metaphorstar.github.io/figures.html#tab15) | [PDF](../assets/tables/MetaphorStar-Table15.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table15.png) | [p. 20](https://arxiv.org/pdf/2602.10575v2#page=20) |
| 16 | [Proposition statistics](https://metaphorstar.github.io/figures.html#tab16) | [PDF](../assets/tables/MetaphorStar-Table16.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table16.png) | [p. 20](https://arxiv.org/pdf/2602.10575v2#page=20) |
| 17 | [Exact McNemar tests across feasible pairings](https://metaphorstar.github.io/figures.html#tab17) | [PDF](../assets/tables/MetaphorStar-Table17.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table17.png) | [p. 21](https://arxiv.org/pdf/2602.10575v2#page=21) |
| 18 | [Additional held-out evaluation of three API models](https://metaphorstar.github.io/figures.html#tab18) | [PDF](../assets/tables/MetaphorStar-Table18.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table18.png) | [p. 21](https://arxiv.org/pdf/2602.10575v2#page=21) |
| 19 | [MetaphorGRPO training settings in EasyR1](https://metaphorstar.github.io/figures.html#tab19) | [PDF](../assets/tables/MetaphorStar-Table19.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table19.png) | [p. 24](https://arxiv.org/pdf/2602.10575v2#page=24) |
| 20 | [Complete comparison on the same 50 entries](https://metaphorstar.github.io/figures.html#tab20) | [PDF](../assets/tables/MetaphorStar-Table20.pdf) · [4K PNG](../assets/Main_results.png) | [p. 25](https://arxiv.org/pdf/2602.10575v2#page=25) |
| 21 | [All 18 true–false statements for the comic](https://metaphorstar.github.io/figures.html#tab21) | [PDF](../assets/tables/MetaphorStar-Table21.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table21.png) | [p. 26](https://arxiv.org/pdf/2602.10575v2#page=26) |

[Evaluation protocol](../evaluation/README.md) · [Held-out comic](../assets/frog-prince.jpg) · [Method figure](https://arxiv.org/pdf/2602.10575v2#page=4)
