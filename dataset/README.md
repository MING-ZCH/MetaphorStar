# MetaphorQA and MetaphorBench

A statement asks about one detail of an image or one part of its interpretation. A reference answer is either `T` or `F`. An **entry** pairs an image with a specific interpretation. Two entries can therefore share an image.

[Splits and image counts](../assets/tables/MetaphorStar-Table02.pdf) · [Question statistics](../assets/tables/MetaphorStar-Table12.pdf) · [All 18 claims for the comic](../assets/tables/MetaphorStar-Table21.pdf)

## Downloads

The release keeps its original Hugging Face identifiers so existing training commands continue to work.

| Paper name | Release | Entries | Unique images | Statements | Use |
| --- | --- | ---: | ---: | ---: | --- |
| MetaphorQA-Lite | [TFQ-Data-Lite](https://huggingface.co/datasets/MING-ZCH/TFQ-Data-Lite) | 100 | 100 | 984 | All three main models |
| MetaphorQA-Full | [TFQ-Data-Full](https://huggingface.co/datasets/MING-ZCH/TFQ-Data-Full) | 1,384 | 1,178 | 13,607 | Training-size study |
| MetaphorBench | [TFQ-Bench-Lite](https://huggingface.co/datasets/MING-ZCH/TFQ-Bench-Lite) | 50 | 44 | 492 | Held-out evaluation |
| MetaphorBench-Full | [TFQ-Bench-Full](https://huggingface.co/datasets/MING-ZCH/TFQ-Bench-Full) | 1,434 | 1,222 | 14,099 | Complete pool including training examples |

MetaphorQA-Lite is a subset of MetaphorQA-Full. **Use the Lite benchmark for the 50-item comparison.** The Full benchmark includes training examples. The [larger evaluation](../results/held-out.csv) in Table 7 uses 1,236 entries with 12,165 statements held out from Lite training.

The released training and test rows contain `images`, `problem` and `answer`. Pass one image and one statement at a time. Keep the original entry identifier or image path for [evaluation](../evaluation/README.md). Grouping identical pixels together would collapse 50 test entries to 44.

## How the statements were built

[II-Bench](https://github.com/II-Bench/II-Bench) provides a human description and interpretation. Several vision-language models proposed 5–10 statements per entry, including plausible misreadings of the same picture. We compared their labels, retained consistent statements and reviewed them manually. After filtering, each entry has 4–10 statements.

The test set contains 8–10 statements per entry. Three annotators independently checked all 492 labels, with at least 98% mean pairwise agreement. The paper reports zero overlap between the 44 test images and the 1,178 training images under exact and perceptual hashing.

[Data construction and splits](https://openreview.net/pdf?id=O2ZUx1KvnA#page=4) · [Annotation checks](https://openreview.net/pdf?id=O2ZUx1KvnA#page=18) · [Split table as PNG](../assets/TFQ_Data_Bench.png)

## Generating new candidates

The [example generator](construct_TFQ.py) runs one model and saves candidate questions. Reproducing the final dataset also requires cross-checks across generators, manual review and split construction. The published data above is ready to use.

From the repository root, install the lightweight dependencies in a virtual environment. Provide `dataset/II-Bench.json` as an array of entries. Each entry requires a local image and a reference explanation. The script requests a description only when one is missing.

```json
[
  {
    "local_path": "images/test-1.jpg",
    "meta_data": {
      "description": "A description of the visible elements.",
      "explanation": "The intended implication of this picture."
    }
  }
]
```

Set `OPENAI_API_KEY` through the environment. The optional `OPENAI_API_URL` is the full chat completions endpoint. The generator sends images and annotations to that endpoint and can incur API charges. Use only data you have permission to submit.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dataset/construct_TFQ.py
```

The script saves candidates to `dataset/train/TFQ_II-Bench.json`. Each record contains the image path, description, interpretation and parallel lists of statements and labels. Resuming skips completed image–interpretation pairs. Keep separate output files for separate generators.
