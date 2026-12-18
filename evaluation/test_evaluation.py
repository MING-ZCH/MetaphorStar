"""Offline checks for the released scorers. No model downloads or judge calls."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import eval_MCQ as mcq
import eval_OSQ as osq
import eval_TFQ as tfq


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "predictions.json"
        self.scores = root / "scores.json"
        self.summary = root / "summary.txt"

    def write(self, data):
        self.source.write_text(json.dumps(data), encoding="utf-8")
        return self.source

    @staticmethod
    def row(entry, qid, label, answer):
        return dict(Entry_ID=entry, Question_ID=qid, Question="Example",
                    Image_URL="shared.jpg", Ground_Truth=label, Model_Output=answer)

    def test_same_image_different_interpretations(self):
        rows = [self.row(0, 1, "T", "<answer>T</answer>"), self.row(0, 2, "F", "T"),
                self.row(1, 1, "F", "Answer: F")]
        result = tfq.evaluate_accuracy(self.write(rows))
        self.assertEqual(result["Accuracy"], 2 / 3)
        self.assertEqual(result["Group_Accuracy"], 1 / 2)
        with self.assertRaises(ValueError):
            tfq.evaluate_accuracy(self.source, metaphorbench=True)

    def test_legacy_path_and_missing_id(self):
        row = self.row(0, 1, "F", "")
        del row["Entry_ID"]
        result = tfq.evaluate_accuracy(self.write([row]))
        self.assertEqual((result["Empty_Answers"], result["Group_Accuracy"]), (1, 0))
        del row["Image_URL"]
        with self.assertRaises(ValueError):
            tfq.evaluate_accuracy(self.write([row]))

    def test_benchmark_layout(self):
        rows = [self.row(i, j, "TF"[j % 2], "TF"[j % 2]) for i in range(50)
                for j in range(9 if i < 8 else 10)]
        self.assertEqual(tfq.evaluate_accuracy(self.write(rows), metaphorbench=True)["Group_Correct"], 50)
        rows[-1]["Question_ID"] = rows[-2]["Question_ID"]
        with self.assertRaises(ValueError):
            tfq.evaluate_accuracy(self.write(rows), metaphorbench=True)

    def test_multiple_choice(self):
        rows = [self.row(i, i, "C", answer) for i, answer in
                enumerate(("C", "Answer: C", "<answer>A</answer><answer>C</answer>", ""))]
        result = mcq.evaluate_accuracy(self.write(rows))
        self.assertEqual(result["Accuracy"], 0.75)
        self.assertEqual(result["Empty_Answers"], 1)

    @patch.object(osq, "GPT_OSQ_EN")
    def test_resume_three_ratings(self, judge):
        data = [self.row(i, i, "Reference", "My answer") for i in range(2)]
        self.write(data)
        judge.side_effect = ["[4]", "[3 points]", "not a rating"]
        with self.assertRaises(ValueError):
            osq.run_evaluation(self.source, self.scores, runs=3)
        with self.assertRaises(ValueError):
            osq.calculate_average_score(self.scores, self.summary)
        judge.reset_mock()
        judge.side_effect = ["[5]", "[1]", "[1]", "[4]"]
        results = osq.run_evaluation(self.source, self.scores, runs=3)
        self.assertEqual([r["score"] for r in results], [4, 2])
        self.assertEqual(osq.calculate_average_score(self.scores, self.summary), (3, 2))
        osq.run_evaluation(self.source, self.scores, runs=3)
        self.assertEqual(judge.call_count, 4)
        data[0]["Model_Output"] = "Changed output"
        with self.assertRaises(ValueError):
            osq.run_evaluation(self.write(data), self.scores, runs=3)

    def test_invalid_ratings(self):
        for raw in ("0", "[6]", "3.5", "4 or 5", None, "[1] [5]"):
            with self.assertRaises(ValueError):
                osq.parse_rating(raw)

    def test_duplicate_open_answers(self):
        row = self.row(1, 1, "Reference", "A")
        with self.assertRaises(ValueError):
            osq.run_evaluation(self.write([row, row]), self.scores, runs=3)


if __name__ == "__main__":
    unittest.main()
