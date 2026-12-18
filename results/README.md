# MetaphorStar results

These CSV files contain the aggregate results reported in the [ICLR 2027 paper on OpenReview](https://openreview.net/forum?id=O2ZUx1KvnA). The [project page](https://metaphorstar.github.io/#experiments) and this repository use the same data.

| Experiment | Data | Paper | Figure |
| --- | --- | --- | --- |
| Main comparison, 32 baselines and five trained models | [CSV](metaphorbench.csv) | [Tables 5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) and [19](https://openreview.net/pdf?id=O2ZUx1KvnA#page=23) | [All models](../assets/Main_results.png) · [Scaling](../assets/Model_Scaling.png) · [Backbones](../assets/Different_Architecture.png) |
| 1,236 held-out entries, 12,165 statements | [CSV](held-out.csv) | [Table 7](https://openreview.net/pdf?id=O2ZUx1KvnA#page=7) | [Switch metrics](https://metaphorstar.github.io/#held-out) |
| GoFigure, CII-Bench and image controls | [CSV](external.csv) | [Figure 3](https://openreview.net/pdf?id=O2ZUx1KvnA#page=8) | [Transfer](../assets/external-transfer.png) |
| General visual tasks | [CSV](visual-benchmarks.csv) | [Table 6](https://openreview.net/pdf?id=O2ZUx1KvnA#page=6) | [All metrics](../assets/General_results.png) |
| Training set size, 7B | [CSV](data-scaling.csv) | [Table 8](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) | [Training size](../assets/Data_Scaling.png) |
| Training strategies, 7B | [CSV](training-strategies.csv) | [Table 9](https://openreview.net/pdf?id=O2ZUx1KvnA#page=9) and [Section 6.5](https://openreview.net/pdf?id=O2ZUx1KvnA#page=10) | [Comparison](../assets/Different_Training_Strategy.png) · [Entropy curve](../assets/policy-entropy.jpg) |

## Reading the numbers

- Percentage columns use 0–100. Strict TFQ requires all statements in one entry to be correct. Per-proposition accuracy gives each statement equal weight. MCQ is six-way accuracy. OSQ is a score from 1 to 5.
- The main models use MetaphorQA-Lite (984 statements). The 84% strict result in the 7B scaling experiment uses 13,607 statements. See [the split table](../assets/TFQ_Data_Bench.png).
- The ten reasoning scores come from nine benchmarks because ZeroBench reports main and sub-questions separately. The average rows preserve the rounding in Table 6. Compare base and trained models under the same evaluation settings.
- The final two rows of the training strategy comparison isolate the effect of supervised warmup before RL. The entropy values are reported in Section 6.5.

[Method figure in PDF](../assets/MetaphorStar-Fig2.pdf) · [4K PNG](../assets/MetaphorStar-Fig2.png) · [Original Figure 2](../assets/metaphorgrpo.jpg) · [Held-out comic](../assets/frog-prince.jpg) · [Evaluation protocol](../evaluation/README.md)
