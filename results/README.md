# MetaphorStar results

These CSV files contain the aggregate results reported in the [ICLR 2027 paper on OpenReview](https://openreview.net/forum?id=O2ZUx1KvnA). The [project page](https://metaphorstar.github.io/#experiments) and this repository use the same data.

| Experiment | Data | Paper | Figure |
| --- | --- | --- | --- |
| Main comparison, 32 baselines and five trained models | [CSV](metaphorbench.csv) | [Tables 5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) and [19](https://openreview.net/pdf?id=O2ZUx1KvnA#page=23) | [All models](../assets/Main_results.png) · [Scaling](../assets/Model_Scaling.png) · [Backbones](../assets/Different_Architecture.png) |
| 1,236 held-out entries, 12,165 statements | [CSV](held-out.csv) | [Table 7](https://openreview.net/pdf?id=O2ZUx1KvnA#page=7) | [Switch metrics](https://metaphorstar.github.io/#held-out) |
| GoFigure, CII-Bench and image controls | [CSV](external.csv) | [Figure 3](https://openreview.net/pdf?id=O2ZUx1KvnA#page=8) | [Transfer](../assets/external-transfer.png) |
| General visual tasks | [CSV](visual-benchmarks.csv) | [Table 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) | [All metrics](../assets/General_results.png) |
| Training set size, 7B | [CSV](data-scaling.csv) | [Table 8](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) | [Training size](../assets/Data_Scaling.png) |
| Training strategies, 7B | [CSV](training-strategies.csv) | [Table 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) and [Section 6.5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=10) | [Comparison](../assets/Different_Training_Strategy.png) · [Entropy curve](../assets/MetaphorStar-Fig5.pdf) |

[All 21 tables as JSON](tables.json) · [Table 6 with the reported changes](visual-reported.csv) · [Exact McNemar bounds](significance.csv)

## Reading the numbers

- Percentage columns use 0–100. Strict TFQ requires all statements in one entry to be correct. Per-proposition accuracy gives each statement equal weight. MCQ is six-way accuracy. OSQ is a score from 1 to 5.
- The main models use MetaphorQA-Lite (984 statements). The 84% strict result in the 7B scaling experiment uses 13,607 statements. See [the split table](../assets/TFQ_Data_Bench.png).
- The ten reasoning scores come from nine benchmarks because ZeroBench reports main and sub-questions separately. The average rows preserve the rounding in Table 6. Compare base and trained models under the same evaluation settings.
- The final two rows of the training strategy comparison isolate the effect of supervised warmup before RL. The entropy values are reported in Section 6.5.

The 32B strict score on the larger test goes from 52.3% to 76.1%. Table 7 reports a gain of 23.7 percentage points. Use the reported changes in Tables 6 and 7 when rounded endpoints differ.

## Figures and tables

[Browse by number](https://metaphorstar.github.io/figures.html) · [All 29 as a bookmarked PDF](../assets/MetaphorStar-Figures-and-Tables.pdf)

The numbering follows the [ICLR paper](https://openreview.net/forum?id=O2ZUx1KvnA). The comic in Figures 1 and 2 is by Rémi Lascault. Figure 5 preserves the [original training trace](../assets/policy-entropy.jpg). Each token map in Figure 8 retains its own color scale. Figures 3, 4 and 7 are drawn from the corresponding scores above.

### Figures

| No. | View | Files | Source |
| ---: | --- | --- | --- |
| 1 | [From perception to implication](https://metaphorstar.github.io/figures.html#fig1) | [PDF](../assets/MetaphorStar-Fig1.pdf) · [4K PNG](../assets/Teaser.png) | [p. 2](https://openreview.net/pdf?id=O2ZUx1KvnA#page=2) |
| 2 | [How MetaphorGRPO works](https://metaphorstar.github.io/figures.html#fig2) | [PDF](../assets/MetaphorStar-Fig2.pdf) · [4K PNG](../assets/MetaphorStar-Fig2.png) | [p. 4](https://openreview.net/pdf?id=O2ZUx1KvnA#page=4) |
| 3 | [Transfer beyond II-Bench](https://metaphorstar.github.io/figures.html#fig3) | [PDF](../assets/MetaphorStar-Fig3.pdf) · [4K PNG](../assets/external-transfer.png) | [p. 8](https://openreview.net/pdf?id=O2ZUx1KvnA#page=8) |
| 4 | [Model size and question format](https://metaphorstar.github.io/figures.html#fig4) | [PDF](../assets/MetaphorStar-Fig4.pdf) · [4K PNG](../assets/Model_Scaling.png) | [p. 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) |
| 5 | [Policy entropy during training](https://metaphorstar.github.io/figures.html#fig5) | [PDF](../assets/MetaphorStar-Fig5.pdf) · [4K PNG](../assets/MetaphorStar-Fig5.png) | [p. 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) |
| 6 | [How open responses are scored](https://metaphorstar.github.io/figures.html#fig6) | [PDF](../assets/MetaphorStar-Fig6.pdf) · [4K PNG](../assets/MetaphorStar-Fig6.png) | [p. 20](https://openreview.net/pdf?id=O2ZUx1KvnA#page=20) |
| 7 | [MetaphorGRPO on five backbones](https://metaphorstar.github.io/figures.html#fig7) | [PDF](../assets/MetaphorStar-Fig7.pdf) · [4K PNG](../assets/Different_Architecture.png) | [p. 24](https://openreview.net/pdf?id=O2ZUx1KvnA#page=24) |
| 8 | [Token entropy across question formats](https://metaphorstar.github.io/figures.html#fig8) | [PDF](../assets/MetaphorStar-Fig8.pdf) · [4K PNG](../assets/MetaphorStar-Fig8.png) | [p. 25](https://openreview.net/pdf?id=O2ZUx1KvnA#page=25) |

### Tables

| No. | View | Files | Source |
| ---: | --- | --- | --- |
| 1 | [Training signals for visual metaphor interpretation](https://metaphorstar.github.io/figures.html#tab1) | [PDF](../assets/tables/MetaphorStar-Table01.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table01.png) | [p. 4](https://openreview.net/pdf?id=O2ZUx1KvnA#page=4) |
| 2 | [MetaphorQA training splits and MetaphorBench evaluation pools](https://metaphorstar.github.io/figures.html#tab2) | [PDF](../assets/tables/MetaphorStar-Table02.pdf) · [4K PNG](../assets/TFQ_Data_Bench.png) | [p. 5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=5) |
| 3 | [Examples from three MetaphorQA images](https://metaphorstar.github.io/figures.html#tab3) | [PDF](../assets/tables/MetaphorStar-Table03.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table03.png) | [p. 5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=5) |
| 4 | [MetaphorGRPO training template](https://metaphorstar.github.io/figures.html#tab4) | [PDF](../assets/tables/MetaphorStar-Table04.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table04.png) | [p. 5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=5) |
| 5 | [MetaphorBench and High-Level Bench-EN](https://metaphorstar.github.io/figures.html#tab5) | [PDF](../assets/tables/MetaphorStar-Table05.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table05.png) | [p. 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) |
| 6 | [Transfer to visual reasoning and understanding](https://metaphorstar.github.io/figures.html#tab6) | [PDF](../assets/tables/MetaphorStar-Table06.pdf) · [4K PNG](../assets/General_results.png) | [p. 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) |
| 7 | [Strict and per-question accuracy on the larger test set](https://metaphorstar.github.io/figures.html#tab7) | [PDF](../assets/tables/MetaphorStar-Table07.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table07.png) | [p. 7](https://openreview.net/pdf?id=O2ZUx1KvnA#page=7) |
| 8 | [Training set size and reward weight at 7B](https://metaphorstar.github.io/figures.html#tab8) | [PDF](../assets/tables/MetaphorStar-Table08.pdf) · [4K PNG](../assets/Data_Scaling.png) | [p. 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) |
| 9 | [Prompting, supervised warmup and direct RL](https://metaphorstar.github.io/figures.html#tab9) | [PDF](../assets/tables/MetaphorStar-Table09.pdf) · [4K PNG](../assets/Different_Training_Strategy.png) | [p. 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) |
| 10 | [TFQ and MCQ rewards with matched training updates](https://metaphorstar.github.io/figures.html#tab10) | [PDF](../assets/tables/MetaphorStar-Table10.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table10.png) | [p. 10](https://openreview.net/pdf?id=O2ZUx1KvnA#page=10) |
| 11 | [Image domains, formats and sentiment](https://metaphorstar.github.io/figures.html#tab11) | [PDF](../assets/tables/MetaphorStar-Table11.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table11.png) | [p. 17](https://openreview.net/pdf?id=O2ZUx1KvnA#page=17) |
| 12 | [Proposition statistics](https://metaphorstar.github.io/figures.html#tab12) | [PDF](../assets/tables/MetaphorStar-Table12.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table12.png) | [p. 17](https://openreview.net/pdf?id=O2ZUx1KvnA#page=17) |
| 13 | [Exact McNemar tests across feasible pairings](https://metaphorstar.github.io/figures.html#tab13) | [PDF](../assets/tables/MetaphorStar-Table13.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table13.png) | [p. 18](https://openreview.net/pdf?id=O2ZUx1KvnA#page=18) |
| 14 | [Additional held-out evaluation of three API models](https://metaphorstar.github.io/figures.html#tab14) | [PDF](../assets/tables/MetaphorStar-Table14.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table14.png) | [p. 18](https://openreview.net/pdf?id=O2ZUx1KvnA#page=18) |
| 15 | [Image controls on 1,236 held-out entries](https://metaphorstar.github.io/figures.html#tab15) | [PDF](../assets/tables/MetaphorStar-Table15.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table15.png) | [p. 19](https://openreview.net/pdf?id=O2ZUx1KvnA#page=19) |
| 16 | [Prompt and image-free training controls at 7B](https://metaphorstar.github.io/figures.html#tab16) | [PDF](../assets/tables/MetaphorStar-Table16.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table16.png) | [p. 19](https://openreview.net/pdf?id=O2ZUx1KvnA#page=19) |
| 17 | [Chain-of-thought prompting on proprietary models](https://metaphorstar.github.io/figures.html#tab17) | [PDF](../assets/tables/MetaphorStar-Table17.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table17.png) | [p. 22](https://openreview.net/pdf?id=O2ZUx1KvnA#page=22) |
| 18 | [MetaphorGRPO training settings in EasyR1](https://metaphorstar.github.io/figures.html#tab18) | [PDF](../assets/tables/MetaphorStar-Table18.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table18.png) | [p. 22](https://openreview.net/pdf?id=O2ZUx1KvnA#page=22) |
| 19 | [Complete comparison on the same 50 entries](https://metaphorstar.github.io/figures.html#tab19) | [PDF](../assets/tables/MetaphorStar-Table19.pdf) · [4K PNG](../assets/Main_results.png) | [p. 23](https://openreview.net/pdf?id=O2ZUx1KvnA#page=23) |
| 20 | [SFT schedule, learning rate and entropy bonus](https://metaphorstar.github.io/figures.html#tab20) | [PDF](../assets/tables/MetaphorStar-Table20.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table20.png) | [p. 24](https://openreview.net/pdf?id=O2ZUx1KvnA#page=24) |
| 21 | [All 18 true–false statements for the comic](https://metaphorstar.github.io/figures.html#tab21) | [PDF](../assets/tables/MetaphorStar-Table21.pdf) · [4K PNG](../assets/tables/MetaphorStar-Table21.png) | [p. 26](https://openreview.net/pdf?id=O2ZUx1KvnA#page=26) |

[Evaluation protocol](../evaluation/README.md) · [Held-out comic](../assets/frog-prince.jpg) · [Original method figure](../assets/metaphorgrpo.jpg)
