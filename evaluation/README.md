# Evaluation

The main experiment evaluates the same **50 entries** in three formats. MetaphorBench supplies the true–false statements. [High-Level Bench-EN](https://github.com/MING-ZCH/Let-Androids-Dream-of-Electric-Sheep) supplies the multiple-choice and open questions. These scripts score existing predictions. Model inference is a separate step.

| Format | Scoring unit | Sampling temperature / top-p | Metric |
| --- | --- | --- | --- |
| TFQ, true–false | 492 separate prompts grouped into 50 entries | 0.5 / 0.9 | Percentage of entries with every answer correct |
| MCQ, multiple choice | 50 questions, six options each | 0.5 / 0.9 | Percentage of correct choices |
| OSQ, open response | 50 answers with human references | 0.7 / 0.9 | Mean of three GPT-4o ratings per answer, 1–5 |

[Evaluation protocol](https://openreview.net/pdf?id=O2ZUx1KvnA#page=21) · [Judge rubric](https://openreview.net/pdf?id=O2ZUx1KvnA#page=20) · [All 37 model results](../results/metaphorbench.csv)

[Scoring rubric and judge prompt](../assets/MetaphorStar-Fig6.pdf) · [Paired significance tests](../assets/tables/MetaphorStar-Table13.pdf) · [Image controls](../assets/tables/MetaphorStar-Table15.pdf)

## Input

Run the commands from the repository root. Each prediction file is a JSON array. Use the following fields for TFQ and MCQ.

```json
[
  {
    "Entry_ID": "E5",
    "Question_ID": "E5-1",
    "Image_URL": "images/frog.jpg",
    "Question": "The heart suggests affection.",
    "Ground_Truth": "T",
    "Model_Output": "<answer>T</answer>"
  }
]
```

This shortened example illustrates the file format. For the benchmark, use the original statement text and supply all the predictions. Put only one statement in each prompt. For MCQ, the label and prediction are option letters. A tagged answer takes precedence over an untagged answer.

## True–false and multiple choice

```bash
python evaluation/eval_TFQ.py predictions/tfq.json --metaphorbench
python evaluation/eval_MCQ.py predictions/mcq.json
```

Both scorers work offline and write a report next to the input file. The TFQ scorer returns two accuracies.

- **Strict item accuracy** is the main paper metric. All 8–10 judgments for an entry must be correct. One wrong answer costs one of the 50 items, or two percentage points.
- **Proposition accuracy** counts the 492 statements individually. With only one error, this would be 491/492, or 99.80%, compared with 49/50, or 98%, for strict accuracy.

Use a separate `Entry_ID` for each interpretation. The 50 entries use 44 distinct images. If no row provides an `Entry_ID`, the evaluator uses the original `Image_URL` path as a compatibility fallback. This works only if the filenames distinguish the entries. Preserve the original names even when pixels are identical.

The `--metaphorbench` option checks the number of entries and statements, the range of group sizes, both labels per group and uniqueness of question IDs within each group. Omit it for smaller checks or the separate [1,236-entry evaluation](../results/held-out.csv).

## Open responses

Here `Image_URL` must be a readable local path. Set `Ground_Truth` to the human interpretation and `Model_Output` to the model’s full answer. Use one row per entry, with a unique `Entry_ID`.

Install the dependencies in a virtual environment and supply `OPENAI_API_KEY` through the environment. The optional `OPENAI_API_URL` is a complete chat completions endpoint. The judge receives the image, the human interpretation and the model output. Use only material you have permission to send.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluation/eval_OSQ.py predictions/osq.json --runs 3 --output results-local/osq.scores.json
```

The paper uses **three independent judgments per answer** at temperature zero. A fresh 50-item run makes 150 requests and may incur charges. The single-run default preserves the original request count for quick checks. Use a separate output path for each model, language and run count. The released judge snapshot is `gpt-4o-2024-11-20`. Availability depends on the endpoint.

Each valid rating is saved immediately. Rerun the same command to resume. A malformed rating stops the run so it cannot count as a zero. The final text summary averages the item means. The paper discusses a potential preference for longer responses after supervised fine-tuning. Report OSQ alongside the two exact-match metrics.

## Offline scorer tests

```bash
python -m unittest discover -s evaluation -v
```

These tests cover shared images, malformed benchmark layouts, empty outputs, answer parsing, invalid ratings and resuming interrupted judgments. The OSQ tests use a simulated judge.
