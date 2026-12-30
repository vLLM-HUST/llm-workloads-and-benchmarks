"""Regression tests for the independent R11 C8 publication."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


replay = load_script("replay", "reports/r11-35b-synthetic-c8-20261230/recompute.py")
public = load_script("public", "scripts/build_public_site.py")


class TestR11SyntheticC8(unittest.TestCase):
    def test_public_projection_and_replay(self):
        raw = replay.build()
        self.assertEqual(raw, replay.OUTPUT.read_bytes())
        data = json.loads(raw)
        self.assertEqual(public.project_json(data, set()), data)
        self.assertFalse(data["paired"])
        self.assertFalse(data["controller"])
        for profile, n, expected in zip(
            data["profiles"], (457, 204), (386.50, 171.33), strict=True
        ):
            arm = profile["arm"]
            self.assertEqual(arm["role"], "B1")
            self.assertEqual(arm["physical_cards"], [0, 1])
            self.assertEqual(arm["successful"], n)
            self.assertEqual(arm["failed"], 0)
            self.assertAlmostEqual(arm["output_tokens_per_second"], expected, places=2)
        history = data["historical"]
        self.assertEqual(history["physical_cards"], [2, 3])
        self.assertEqual(
            set(history["cost"]), {"mmlu", "real-context-multi-tenant-formal"}
        )
        for key, field, unresolved in (
            ("hle", "unresolved", 1),
            ("frontier", "judge_unresolved", 5),
        ):
            tracks = history["quality"][key]["tracks"]
            self.assertEqual(sum(row[field] for row in tracks.values()), unresolved)

    def test_reject_wrong_measurement_seal(self):
        catalog = json.loads(
            (replay.DATA / "engine-release-history-v1.json").read_bytes()
        )
        entry = next(row for row in catalog["entries"] if row["id"] == "r11")
        for key in ("hle", "frontier", "mmlu", "real-context-multi-tenant-formal"):
            row = next(m for m in entry["measurements"] if m["id"] == key)
            arm = next(a for a in row["arms"] if a["role"] == "r11")
            seal = arm["source_seal_sha256"]
            arm["source_seal_sha256"] = "0" * 64
            with self.subTest(task=key), self.assertRaises(AssertionError):
                replay.historical(entry)
            arm["source_seal_sha256"] = seal

    def test_reject_truncated_request(self):
        source = json.loads(replay.TIMINGS.read_bytes())
        source["phases"]["4096-formal"]["requests"][0][4] -= 1
        with self.assertRaises(AssertionError):
            replay.profile(source, "4096", "4K / C8", 4115)
