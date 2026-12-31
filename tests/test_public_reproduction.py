"""Public reproduction is bounded by the frozen aggregates and disclosure scope."""

from pathlib import Path
import copy
import hashlib
import json
import re
import runpy
import unittest

DATA = Path(__file__).resolve().parents[1] / "website-publication" / "data"
DIR = DATA / "public-reproduction-v1"
CHECK = runpy.run_path(str(DIR / "recompute.py"))
CATALOG = json.loads((DIR / "records.json").read_bytes())


class TestPublicReproduction(unittest.TestCase):
    def test_release_and_development_pairs(self):
        history = json.loads((DATA / "engine-release-history-v1.json").read_bytes())
        sr = json.loads((DATA / "sr-development-results-v1.json").read_bytes())
        releases = {e["id"]: e for e in history["entries"]}
        entries = [
            *sr["entries"],
            releases["r8"],
            releases["r9"],
            history["archived_r10"],
            releases["r10"],
            releases["r11"],
        ]
        for entry, item in zip(entries, CATALOG["records"][33:41]):
            self.assertEqual(
                item["key"], hashlib.sha256(entry["release_url"].encode()).hexdigest()
            )
            trials = entry.get("rows") or entry["measurements"]
            pairs = item["data"]["pairs"]
            self.assertEqual(len(trials), len(pairs))
            for source, row in zip(trials, pairs):
                self.assertEqual(row["workload"], source["id"])
                for parent, arm in zip(
                    source["arms"], (row["control"], row["candidate"])
                ):
                    self.assertEqual(arm, {k: parent[k] for k in arm})
                    self.assertIn("output_tokens_per_second", arm)

    def test_arithmetic_and_rejection(self):
        data = copy.deepcopy(CATALOG)
        rows, arms, checks = CHECK["calculate"](data)
        self.assertEqual((len(rows), arms, checks), (80, 76, (168, 42)))
        data["records"][40]["data"]["pairs"][0]["control"]["duration_seconds"] *= 2
        with self.assertRaises(ValueError):
            CHECK["calculate"](data)

    def test_minimal_records(self):
        items = CATALOG["records"]
        self.assertEqual([e["number"] for e in items], list(range(1, 51)))
        self.assertEqual(len({r["key"] for r in items}), 50)
        for record in items:
            self.assertRegex(record["key"], "^[a-f0-9]{64}$")
            self.assertTrue(record["reference"].startswith(("/", "https://")))
            for lang in ("zh", "en"):
                for k in ("title", "summary", "omitted"):
                    self.assertTrue(record[f"{k}_{lang}"].strip())
            text = json.dumps(record["data"]).lower()
            self.assertNotRegex(text, r'"/(?:home|root|tmp)/|https?://|[\w.-]+@[\w.-]+')
            for key in re.findall(r'"([^"]+)":', text):
                self.assertNotIn(
                    key,
                    (
                        "physical_cards",
                        "hostname",
                        "account",
                        "password",
                        "token",
                        "secret",
                        "prompt",
                        "answer",
                        "command",
                        "email",
                        "endpoint",
                        "env",
                        "argv",
                        "pid",
                    ),
                )
