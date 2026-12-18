"""Score open responses with the Figure 6 rubric. Each run is a separate request."""

import argparse
import base64
import json
import mimetypes
import os
import re
from pathlib import Path
from statistics import mean

import requests
from tqdm import tqdm

# Keep the wording of the English judge prompt in Figure 6(b).
prompt_OSQ = """# Role
You are an impartial judge who is familiar with Internet culture and memes, and is good at digging out and analyzing the deep meaning of Internet memes.
## Attention
You are responsible for evaluating the quality of the answer provided by the model for Internet culture and memes. Your evaluation should refer to the human answer and image, and score based on the Evaluation Standard.
## Evaluation Standard
- [1 point]: Fails to capture key elements within the image (such as text, and important entities). Does not identify emotions, domain, or rhetorical devices. Only provides a superficial description of surface-level information, lacking depth and creativity, with a significant gap from the standard answer.
- [2 points]: Captures some key elements within the image, but the identification of emotions, domain, and rhetorical devices is vague. The description of surface-level information is relatively complete, but there is a clear deficiency in exploring deeper meanings, showing a noticeable gap from the standard answer.
- [3 points]: Effectively captures key elements within the image and initially identifies emotions, domain, and rhetorical devices. The description of surface-level information is relatively accurate, and there is some relevant expression of deep meanings. However, there is still room for improvement in depth and creativity, and it is generally close to the standard answer.
- [4 points]: Accurately captures key elements within the image and clearly identifies emotions, domain, and rhetorical devices. The description of surface-level information is detailed and precise, with a relatively deep exploration of deep meanings, demonstrating a certain level of creativity and depth. It is largely consistent with the standard answer but may have minor deficiencies in some details or depth.
- [5 points]: Accurately and precisely captures key elements within the image and profoundly identifies emotions, domain, and rhetorical devices. The description of surface-level information is comprehensive and precise, with unique insights into deep meanings, skillfully integrating image elements with metaphorical implications. It demonstrates exceptional creativity and depth, is highly consistent with the standard answer, and shows a profound grasp of metaphor creation and cultural understanding.
## Standrad Answer:
Human answer: {}
## Constraints
- Avoid any position biases and be as objective as possible
- Do not allow the length of the descriptions to influence your evaluation
- Output your final verdict by strictly following this format: "[ratings]"
## Solve:
Model answer: {}"""
MODEL = "gpt-4o-2024-11-20"


def encode_image(image_path):
    return base64.b64encode(Path(image_path).read_bytes()).decode("ascii")


def GPT_OSQ_EN(url, prompt, explanation, image_implication):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY to request judgments.")
    endpoint = os.environ.get("OPENAI_API_URL", "https://api.openai.com/v1/chat/completions")
    mime = mimetypes.guess_type(str(url))[0] or "image/jpeg"
    image = f"data:{mime};base64,{encode_image(url)}"
    content = [
        {"type": "text", "text": prompt.format(explanation, image_implication)},
        {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
    ]
    payload = {"model": MODEL, "messages": [{"role": "user", "content": content}],
               "temperature": 0, "top_p": 0.9}
    response = requests.post(endpoint, headers={"Authorization": f"Bearer {key}"},
                             json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def GPT_OSQ_ZH(url, prompt, metaphorical_meaning, explanation, image_implication):
    return GPT_OSQ_EN(url, prompt, f"{metaphorical_meaning};{explanation}", image_implication)


def parse_rating(raw):
    """Accept [4], [4 points] or a bare 4. Invalid judgments must not become zeros."""
    match = re.fullmatch(r"(?:\[\s*([1-5])(?:\s+points?)?\s*\]|([1-5]))",
                         str(raw).strip(), flags=re.IGNORECASE)
    if not match:
        raise ValueError("Expected a single rating from 1 to 5. Rerun to resume.")
    return int(match[1] or match[2])


def _entry_id(item):
    value = item.get("Entry_ID", item["Image_URL"])
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).strip():
        raise ValueError("Supply a nonempty Entry_ID for each interpretation.")
    return value


def _save(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def run_evaluation(data_path, output_path, language="en", runs=1):
    """Resume validated judgments. Pass runs=3 for the paper protocol."""
    source, target = Path(data_path), Path(output_path)
    if source.resolve() == target.resolve() or runs < 1 or language not in {"en", "zh"}:
        raise ValueError("Check the output path, run count and language.")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty JSON array.")
    ids = [_entry_id(item) for item in data]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate item. Use a unique Entry_ID for each interpretation.")
    saved = json.loads(target.read_text(encoding="utf-8")) if target.exists() else []
    previous = {row.get("Entry_ID", row["url"]): row for row in saved}
    if len(previous) != len(saved) or not previous.keys() <= set(ids):
        raise ValueError("Output contains duplicate or unrelated entries. Choose a fresh path.")

    results = []
    for idx, (entry_id, item) in enumerate(zip(ids, data)):
        url, reference, answer = item["Image_URL"], item["Ground_Truth"], item["Model_Output"]
        if language == "zh":
            reference = item.get("Metaphorical_Meaning", "") + ";" + reference
        row = {"id": idx, "Entry_ID": entry_id, "url": url, "human_answer": reference,
               "model_answer": answer, "language": language, "judge": MODEL, "runs": runs,
               "ratings": []}
        old = previous.get(entry_id)
        if old is not None:
            for key in ("url", "human_answer", "model_answer", "language", "judge"):
                if old.get(key, row[key]) != row[key]:
                    raise ValueError(f"Entry {entry_id} changed. Choose a fresh output path.")
            if "ratings" not in old:
                if runs != 1:
                    raise ValueError("Use a fresh file for the three-run protocol with the new rubric.")
                row["ratings"] = [parse_rating(old["score"])]
            else:
                if old.get("runs") != runs or len(old["ratings"]) > runs:
                    raise ValueError("Run count changed. Choose a fresh output path.")
                row["ratings"] = [parse_rating(v) for v in old["ratings"]]
            if len(row["ratings"]) == runs:
                row["score"] = mean(row["ratings"])
        results.append(row)

    for row in tqdm(results, desc="Scoring open responses"):
        while len(row["ratings"]) < runs:
            rating = GPT_OSQ_EN(row["url"], prompt_OSQ, row["human_answer"], row["model_answer"])
            row["ratings"].append(parse_rating(rating))
            if len(row["ratings"]) == runs:
                row["score"] = mean(row["ratings"])
            _save(target, results)
    _save(target, results)
    return results


def calculate_average_score(results_path, output_txt_path):
    source, summary = Path(results_path), Path(output_txt_path)
    if source.resolve() == summary.resolve():
        raise ValueError("Keep scores and the summary in separate files.")
    rows = json.loads(source.read_text(encoding="utf-8"))
    scores = []
    for row in rows:
        if "ratings" in row:
            if not row["ratings"] or len(row["ratings"]) != row["runs"]:
                raise ValueError("Incomplete judgments. Resume scoring before reporting the mean.")
            scores.append(mean(parse_rating(v) for v in row["ratings"]))
        else:
            scores.append(parse_rating(row["score"]))
    if not scores:
        raise ValueError("No judgments to summarize.")
    average = mean(scores)
    message = f"OSQ mean: {average:.2f}/5 across {len(scores)} items"
    print(message)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(message + "\n", encoding="utf-8")
    return average, len(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?",
                        default=Path(__file__).with_name("OSQ") / "eval_result.json")
    parser.add_argument("--runs", type=int, default=1,
                        help="Judgments per response. The paper uses 3. Each request may incur costs.")
    parser.add_argument("--language", choices=("en", "zh"), default="en")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scores = args.output or args.predictions.with_suffix(".scores.json")
    summary = scores.with_suffix(".txt")
    if len({path.resolve() for path in (args.predictions, scores, summary)}) != 3:
        parser.error("Input, scores and summary must use distinct file paths.")
    run_evaluation(args.predictions, scores, args.language, args.runs)
    calculate_average_score(scores, summary)


if __name__ == "__main__":
    main()
