# MetaphorStar

**Image Metaphor Understanding and Reasoning with End-to-End Visual Reinforcement Learning**

[Chenhao Zhang](https://ming-zch.github.io/), [Yazhe Niu](https://github.com/PaParaZz1) and [Hongsheng Li](https://www.ee.cuhk.edu.hk/~hsli/)

**[ICLR 2027](https://openreview.net/forum?id=O2ZUx1KvnA)** · [Paper](https://arxiv.org/pdf/2602.10575v2) · [arXiv v2](https://arxiv.org/abs/2602.10575v2) · [Project page](https://metaphorstar.github.io/) · [Models and data](https://huggingface.co/collections/MING-ZCH/metaphorstar)

[Figures and tables](https://metaphorstar.github.io/figures.html) · [Download the complete collection](assets/MetaphorStar-Figures-and-Tables.pdf)

A princess kisses a frog. The frog stays the same, but spots appear on her face. To get the joke, a model has to notice who changes and recognize how the comic twists the ending of *The Frog Prince*.

[![A princess kisses a frog. The frog stays the same, but spots appear on her face. Four true–false questions test what changed and how the ending pokes fun at fairy-tale expectations. Comic by Rémi Lascault.](assets/Teaser.png)](assets/MetaphorStar-Fig1.pdf)

[Figure 1 · PDF](assets/MetaphorStar-Fig1.pdf) · [4K PNG](assets/Teaser.png) · [All 18 statements](assets/tables/MetaphorStar-Table21.pdf) · [Try the questions](https://metaphorstar.github.io/#comic-quiz)

We turn a human interpretation into short true–false statements about the image. Each statement gives the model a separate training signal. With **984 statements from 100 images**, MetaphorStar-7B improves from **28% to 70%** on strict true–false accuracy, from **46% to 74%** on six-way questions and from **2.34 to 3.22 out of 5** on open responses.

## Using the release

| Goal | Where to start |
| --- | --- |
| Run a trained model | [3B](https://huggingface.co/MING-ZCH/MetaphorStar-3B) · [7B](https://huggingface.co/MING-ZCH/MetaphorStar-7B) · [32B](https://huggingface.co/MING-ZCH/MetaphorStar-32B) |
| Inspect the data | [Split definitions and generation script](dataset/README.md) · [Train](https://huggingface.co/datasets/MING-ZCH/TFQ-Data-Lite) · [Test](https://huggingface.co/datasets/MING-ZCH/TFQ-Bench-Lite) |
| Train a policy | [GPU setup and launchers](train/README.md) · [Prompt template](train/examples/format_prompt/TFQ-GRPO_format.jinja) · [Reward function](train/examples/reward_function/TFQ-GRPO_reward.py) |
| Score predictions | [TFQ, MCQ and OSQ protocols](evaluation/README.md) · [Offline tests](evaluation/test_evaluation.py) |
| Compare models | [Interactive results](https://metaphorstar.github.io/#experiments) · [Tables, figures and CSVs](results/README.md) |

## Method

[![The MetaphorStar training loop, Qwen3-VL-8B before and after training, MMMU test results at 7B and 32B, and the 7B warmup study.](assets/MetaphorStar-Fig2.png)](assets/MetaphorStar-Fig2.pdf)

[Rémi Lascault’s comic](assets/frog-prince.jpg) is the held-out example in Figure 1. The [reference answer](https://github.com/MING-ZCH/Let-Androids-Dream-of-Electric-Sheep/blob/1605e7e6b8bad38920a6a60835a6a2f90cd2236c/evaluation/II-Bench.json#L1203-L1233) and [corresponding true–false item](https://huggingface.co/datasets/MING-ZCH/TFQ-Bench-Lite/viewer/default/test?row=400) both address the gap between fairy tales and reality. The five sample answers illustrate the reward. **MetaphorBench-Lite** tests 50 entries. **High-Level Bench-EN** asks about those same entries using multiple choice and open responses. Of the 1,434 entries in the Full pool, [1,236 are held out](https://arxiv.org/pdf/2602.10575v2#page=7) from Lite training.

On **Qwen3-VL-8B**, strict accuracy rises from **44% to 74%**. In a separate experiment with Qwen2.5-VL, **MMMU (test)** rises from 42.0 to 48.8 at 7B and from 33.6 to 49.8 at 32B. At 7B, the average gain is 3.1 points across ten visual reasoning scores and 0.3 across fourteen visual understanding scores. [Table 5](https://arxiv.org/pdf/2602.10575v2#page=6) and [Table 6](https://arxiv.org/pdf/2602.10575v2#page=7) give the full comparison.

[PDF](assets/MetaphorStar-Fig2.pdf) · [4K PNG](assets/MetaphorStar-Fig2.png) · [Figure 2 in the paper](https://arxiv.org/pdf/2602.10575v2#page=4)

**MetaphorQA.** A vision-language model can describe a kiss without understanding why the ending is unexpected. We start from the image description and human interpretation in II-Bench. Several models draft claims about visible details, implications and plausible misreadings. We cross-check labels and review the statements by hand.

**MetaphorGRPO.** Each prompt contains one image and one statement. The policy describes the scene, interprets it and answers T or F. A correct label earns 0.5 points. The required response format earns another 0.5. We compare five responses to the same prompt and update the policy using the standard GRPO objective. Neither a supervised warmup nor an LLM judge is needed for training.

**MetaphorBench.** All 8–10 statements in an entry must be correct for the entry to pass. The 50 held-out entries contain 44 distinct images and 492 statements. High-Level Bench-EN asks about the same entries with six choices or a free-form response. GPT-4o scores each open response three times against a human reference. We report the mean on a 1–5 scale.

## Results

All three checkpoints start from Qwen2.5-VL and train on the same 984 true–false questions. The arrows compare each base model with its trained counterpart.

| Checkpoint | Strict TFQ | Six-way MCQ | Open response / 5 |
| --- | ---: | ---: | ---: |
| [MetaphorStar-3B](https://huggingface.co/MING-ZCH/MetaphorStar-3B) | 20% → **62%** | 48% → **64%** | 2.44 → **3.06** |
| [MetaphorStar-7B](https://huggingface.co/MING-ZCH/MetaphorStar-7B) | 28% → **70%** | 46% → **74%** | 2.34 → **3.22** |
| [MetaphorStar-32B](https://huggingface.co/MING-ZCH/MetaphorStar-32B) | 56% → **74%** | 62% → **78%** | 3.08 → **3.94** |

The [full comparison](assets/tables/MetaphorStar-Table20.pdf) ([CSV](results/metaphorbench.csv)) includes 32 baselines and five models trained with MetaphorGRPO. At 74% strict TFQ accuracy, MetaphorStar-32B ties Qwen3-VL-8B trained with the same method. Its open-response score of 3.94 is the highest observed. Gemini-3.1-Pro leads on multiple choice at 88%.

The TFQ difference between MetaphorStar-32B and Qwen3.8-Max is **two items out of 50** (37 vs. 35, McNemar p ≥ 0.50). The small open-response gap is also within sampling noise. On a [larger held-out evaluation](results/held-out.csv) of 1,236 entries, 7B improves from 39.4% to 71.9% in strict accuracy and from 88.8% to 96.0% per statement.

[Model sizes](assets/MetaphorStar-Fig5.pdf) · [Main comparison](assets/tables/MetaphorStar-Table05.pdf) · [Paired tests](assets/tables/MetaphorStar-Table17.pdf) · [Visual benchmarks](assets/tables/MetaphorStar-Table06.pdf)

### Transfer to new images and tasks

On GoFigure, 7B accuracy rises from 73.0% to 80.8%. Removing the images lowers the trained model’s score to 62.6%. Pairing each statement with the wrong image lowers it further to 54.4%. On the Chinese CII-Bench, six-way accuracy improves from 42.5% to 51.4% after training on English statements.

<p align="center"><a href="assets/MetaphorStar-Fig4.pdf"><img src="assets/external-transfer.png" alt="Accuracy on GoFigure and CII-Bench, plus the 7B image controls on GoFigure." width="740"></a></p>

Across [ten visual reasoning scores](results/visual-benchmarks.csv), the 7B average increases from 32.4 to 35.5. MathVerse improves by 6.2 points and LogicVista by 3.1. The average across 14 visual understanding scores changes little, from 72.4 to 72.7.

### What changed after supervised warmup?

| 7B training | Policy entropy | Strict TFQ | Six-way MCQ | Open response / 5 |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-VL-7B | 1.33 | 28% | 46% | 2.34 |
| Supervised fine-tuning (SFT) | 0.30 | 42% | 28% | 3.34 |
| SFT → MetaphorGRPO | 0.29 | 56% | 28% | **3.66** |
| Direct MetaphorGRPO | 1.23 | **70%** | **74%** | 3.22 |

<p align="center"><a href="assets/MetaphorStar-Fig6.pdf"><img src="assets/MetaphorStar-Fig6.png" alt="Policy entropy during direct RL and RL after supervised warmup, Figure 6." width="620"></a></p>

We call this pattern the **SFT Curse**. In this experiment, the policy became less diverse after imitating one teacher, and subsequent RL did not restore its entropy. Some longer answers offered conflicting interpretations. A judge that rewards detail may give such answers high marks even when they contain mistakes. The result is specific to this teacher and training setup.

[Data scaling](assets/tables/MetaphorStar-Table10.pdf) · [Other backbones](assets/MetaphorStar-Fig3.pdf) · [Training strategies](assets/tables/MetaphorStar-Table11.pdf) · [Token entropy](assets/MetaphorStar-Fig7.pdf) · [All figures and result tables](results/README.md)

## News

- **December 2026** — [arXiv v2](https://arxiv.org/abs/2602.10575v2) adds a larger held-out evaluation and transfer results on GoFigure and CII-Bench.
- **December 2026** — MetaphorStar was accepted at [ICLR 2027](https://openreview.net/forum?id=O2ZUx1KvnA).
- **February 2026** — We posted the first preprint of MetaphorStar.
- **January 2026** — We released the code and data.

## Citation

If you use MetaphorStar in your research, please cite our [ICLR 2027 paper](https://arxiv.org/abs/2602.10575v2).

```bibtex
@inproceedings{zhang2027metaphorstar,
  title     = {{MetaphorStar}: Image Metaphor Understanding and Reasoning with End-to-End Visual Reinforcement Learning},
  author    = {Zhang, Chenhao and Niu, Yazhe and Li, Hongsheng},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2602.10575v2}
}
```

## Acknowledgments and license

The work builds on [II-Bench](https://github.com/II-Bench/II-Bench), [CII-Bench](https://github.com/MING-ZCH/CII-Bench), [LAD](https://github.com/MING-ZCH/Let-Androids-Dream-of-Electric-Sheep), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/volcengine/verl).

The code is released under [Apache 2.0](LICENSE). Third-party images, datasets and model weights retain their respective terms. For questions or collaborations, [open an issue](https://github.com/MING-ZCH/MetaphorStar/issues) or contact [Chenhao Zhang](https://ming-zch.github.io/).
