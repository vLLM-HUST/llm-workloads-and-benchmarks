"""Check independent regrading while retaining each historical population."""

from copy import deepcopy
import csv
import importlib.util
import json
from pathlib import Path
import unittest

REPORT = Path(__file__).resolve().parents[1] / "reports/hle-judge-recheck-20261230"
spec = importlib.util.spec_from_file_location("hle_recheck", REPORT / "recompute.py")
calc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calc)


class HleJudgeRecheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = calc.read(REPORT / "runs.json")["runs"]
        with (REPORT / "decisions.csv").open(encoding="utf8") as f:
            cls.rows = list(csv.DictReader(f))

    def test_public_source(self):
        expected = calc.generate()
        self.assertEqual(json.loads(calc.OUTPUT.read_bytes()), expected)
        self.assertFalse(expected["formal_pair"])
        self.assertTrue(expected["disable_any_whitespace"])
        self.assertEqual(expected["retries"], 0)
        self.assertEqual(
            expected["transition_order"], ["correct", "incorrect", "unresolved"]
        )
        counts = {
            "023": (30, 99, 98),
            "028": (33, 101, 100),
            "030": (30, 94, 93),
            "r4B0": (33, 106, 104),
            "r4B1": (34, 106, 105),
        }
        for key, (correct, unknown, tails) in counts.items():
            with self.subTest(key=key):
                row = (
                    expected["baselines"][calc.BASE[key]]
                    if key in calc.BASE
                    else expected["historical_r4"]["arms"][key[-2:]]
                )
                self.assertEqual(
                    sum(t["original"]["correct"] for t in row["tracks"].values()),
                    correct,
                )
                self.assertEqual(
                    sum(t["original"]["unresolved"] for t in row["tracks"].values()),
                    unknown,
                )
                self.assertEqual(row["old_structural_tails"], tails)
                self.assertEqual(row["new_structural_tails"], 0)

    def test_transitions_match_sealed_judge_receipts(self):
        # From the two track counters in each private rejudge-audit.json.
        # Rows: original, columns: regrade. Order: correct, incorrect, unresolved.
        reference = {
            "023": [
                [[10, 0, 0], [0, 34, 0], [11, 19, 0]],
                [[20, 0, 0], [0, 37, 0], [14, 53, 2]],
            ],
            "028": [
                [[10, 0, 0], [0, 25, 0], [7, 32, 0]],
                [[23, 0, 0], [0, 41, 0], [17, 43, 2]],
            ],
            "030": [
                [[8, 0, 0], [0, 32, 0], [8, 25, 1]],
                [[22, 0, 0], [0, 43, 1], [13, 47, 0]],
            ],
            "r4B0": [
                [[6, 0, 0], [0, 27, 0], [13, 28, 0]],
                [[27, 0, 0], [0, 33, 1], [13, 50, 2]],
            ],
            "r4B1": [
                [[8, 0, 0], [0, 30, 0], [11, 25, 0]],
                [[25, 0, 1], [0, 30, 0], [17, 50, 3]],
            ],
        }
        for key, tables in reference.items():
            with self.subTest(key=key):
                rows = [r for r in self.rows if r["run"] == key]
                tracks = calc.summarize(key, self.meta[key], rows)["tracks"]
                for name, matrix in zip(("gold", "revision"), tables):
                    self.assertEqual(tracks[name]["transitions"], matrix)

    def test_reject_different_solver_or_duplicate_pair(self):
        key = "023"
        rows = [r for r in self.rows if r["run"] == key]
        meta = deepcopy(self.meta[key])
        meta["solver_index_sha256"] = self.meta["030"]["solver_index_sha256"]
        with self.assertRaisesRegex(ValueError, "index binding"):
            calc.summarize(key, meta, rows)
        for bad in [rows[:-1], rows[:-1] + rows[:1]]:
            with self.assertRaises(ValueError):
                calc.summarize(key, self.meta[key], bad)

    def test_historical_solver_seal_and_request_comparison(self):
        for key, other in (("r4B1", "r4B0"), ("r4B0", "r4B1")):
            meta = deepcopy(self.meta[key])
            rows = [r for r in self.rows if r["run"] == key]
            meta["source_seal_sha256"] = self.meta[other]["source_seal_sha256"]
            with self.assertRaisesRegex(ValueError, "solver seal"):
                calc.summarize(key, meta, rows)
        for key, other in (("r4B0", "023"), ("028", "r4B1")):
            meta = deepcopy(self.meta[key])
            meta["request_comparison"] = self.meta[other]["request_comparison"]
            with self.assertRaisesRegex(ValueError, "request comparison"):
                calc.summarize(key, meta, [r for r in self.rows if r["run"] == key])

    def test_unresolved_requires_evidence(self):
        rows = [dict(r) for r in self.rows if r["run"] == "r4B0"]
        old = next(r for r in rows if r["old_failure"] == "structure")
        old["old_tokens"] = "8191"
        with self.assertRaisesRegex(ValueError, "truncation"):
            calc.summarize("r4B0", self.meta["r4B0"], rows)
        old["old_tokens"] = "8192"
        old["old_failure"] = "string"
        with self.assertRaisesRegex(ValueError, "classification"):
            calc.summarize("r4B0", self.meta["r4B0"], rows)
