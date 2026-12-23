"""Inventory regression tests use fixtures, never live credentials."""

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mod_audit as audit
import mod_publish as publish


class CloudAudit(unittest.TestCase):
    def setUp(self):
        self.base = {
            "revision": "b" * 40,
            "repo_id": 7,
            "branch": "main",
            "private": True,
            "archived": False,
        }
        self.rows = {
            audit.ENGINE: self.base.copy(),
            "sample": dict(self.base, repo_id=8),
        }
        self.state = {
            "repos": copy.deepcopy(self.rows),
            "engine": ["one"],
            "blocked": [],
            "pending": {},
        }
        self.doc = {
            "ecosystem": {"components": []},
            "mod-taxonomy": {"components": {}},
            "plugin-workload-navigation": {
                "plugins": {},
                "traits": {"service_cold_start": {}},
            },
            "plugin-workshop-metadata": {"plugins": {}},
            "bonus/catalog": {"groups": [{"id": "tasks", "items": []}], "entries": []},
        }
        self.manifest = {
            "publish": True,
            "id": "sample",
            "title": "Example",
            "creator": "someone",
            "entry": "example.start",
            "host": "Example",
            "implementation": "pkg/example.py",
            "version": "1.2",
            "platform": "CPU",
            "summary_zh": "示例",
            "summary_en": "Example",
            "scope": "other",
            "workload": "service_cold_start",
            "bonus": True,
            "date": "2026-12-23",
        }

    def run_scan(self, paths=None, registry=None):
        def read(name, sha, path):
            if name == audit.ENGINE:
                return json.dumps(
                    {"entries": [{"id": key} for key in (registry or ["one"])]}
                ).encode()
            if path == "pkg/example.py":
                return b"def start(): return 1"
            if path == "pyproject.toml":
                return b'[project]\nversion="1.2"'
            return json.dumps(self.manifest).encode()

        with (
            patch.object(audit, "content", side_effect=read),
            patch.object(
                audit,
                "gh",
                return_value={
                    "login": "someone",
                    "html_url": "https://github.com/someone",
                    "avatar_url": "",
                },
            ),
            patch.object(audit, "changed_files", return_value=paths),
            patch.object(audit, "project_files", return_value=set(paths or [])),
        ):
            return audit.process(self.state, self.rows, self.doc)

    def test_new_private_package(self):
        del self.state["repos"]["sample"]
        paths = ["pkg/example.py", "pkg/.github/mod-catalog.json"]
        self.assertEqual(self.run_scan(paths), 0)
        self.assertEqual(audit.check_tasks(self.doc), 1)
        row = self.doc["ecosystem"]["components"][0]
        self.assertEqual(row["repository_visibility"], "private")
        self.assertEqual(row["maturity"], "experimental")
        self.assertEqual(self.run_scan(paths), 0)
        self.assertEqual(len(self.doc["ecosystem"]["components"]), 1)
        self.doc["ecosystem"]["components"].clear()
        self.doc["bonus/catalog"]["groups"][0]["items"][0]["sources"] = [
            {"kind": "showcase"}
        ]
        with self.assertRaises(ValueError):
            audit.check_tasks(self.doc)

    def test_review_when_ambiguous(self):
        del self.state["repos"]["sample"]
        self.assertEqual(self.run_scan(["package/worker.py"]), 1)
        self.assertEqual(self.run_scan(["pkg/.github/mod-catalog.json"]), 1)
        self.assertFalse(self.doc["ecosystem"]["components"])
        self.manifest["publish"] = False
        self.assertEqual(
            self.run_scan(["pkg/.github/mod-catalog.json", "pkg/example.py"]), 1
        )
        self.assertNotIn("sample", self.state["repos"])

    def test_withheld_repository_does_not_block_unrelated_changes(self):
        self.doc["ecosystem"]["components"].append(
            {"id": "withheld", "canonical_repository": None}
        )
        self.rows["sample"]["revision"] = "e" * 40
        self.assertEqual(self.run_scan(["README.md"]), 0)
        self.assertEqual(self.state["repos"]["sample"], self.rows["sample"])

    def test_changed_source_and_documentation(self):
        row = {
            "id": "sample",
            "public_surface": True,
            "canonical_repository": "https://github.com/vLLM-HUST/sample",
            "repository_visibility": "private",
            "public_effect_zh": "原记录",
        }
        self.doc["ecosystem"]["components"].append(row)
        self.rows["sample"]["revision"] = "c" * 40
        self.assertEqual(self.run_scan(["README.md"]), 0)
        self.assertNotIn("source_observation", row)
        self.rows["sample"]["revision"] = "d" * 40
        self.assertEqual(self.run_scan(["worker.py"]), 0)
        self.assertEqual(row["source_observation"]["revision"], "d" * 40)
        self.assertEqual(row["public_effect_zh"], "原记录")

    def test_multi_package_source_and_stage_guards(self):
        cards = self.doc["ecosystem"]["components"]
        for key in ("adapter", "compose"):
            cards.append(
                {
                    "id": key,
                    "public_surface": True,
                    "canonical_repository": "https://github.com/vLLM-HUST/sample",
                    "repository_visibility": "private",
                    "source_prefixes": [key + "/"],
                }
            )
            self.doc["mod-taxonomy"]["components"][key] = {"kind": "runtime_mod"}
            self.doc["plugin-workload-navigation"]["plugins"][key] = []
            self.doc["plugin-workshop-metadata"]["plugins"][key] = {}
        plan = {
            "implemented": ["adapter"],
            "planned": ["compose"],
            "candidates": [{"id": "graph"}],
        }
        self.doc["ecosystem"]["distribution_plans"] = {"test": plan}
        self.rows["sample"]["revision"] = "d" * 40
        self.assertEqual(self.run_scan(["compose/run.py"]), 0)
        self.assertNotIn("source_observation", cards[0])
        self.assertEqual(cards[1]["source_observation"]["revision"], "d" * 40)
        self.assertEqual(plan["planned"], ["compose"])
        self.rows["sample"]["revision"] = "e" * 40
        self.assertEqual(self.run_scan(["adapter/run.py", "unknown/new.py"]), 1)
        for key in ("adapter", "compose", "graph", "missing"):
            plan["implemented"].append(key)
            with self.assertRaises(ValueError):
                audit.check_tasks(self.doc)
            plan["implemented"].pop()

    def test_internal_sources_remain_with_parent(self):
        parent = {
            "id": "adapter",
            "public_surface": True,
            "repository_visibility": "private",
            "canonical_repository": "https://github.com/vLLM-HUST/sample",
            "source_prefixes": ["pkg/", "runtime/"],
            "internal_component_ids": ["compose", "graph"],
        }
        self.doc["ecosystem"]["components"].append(parent)
        self.rows["sample"]["revision"] = "d" * 40
        self.assertEqual(self.run_scan(["pkg/example.py", "runtime/run.py"]), 0)
        self.assertEqual(parent["source_observation"]["revision"], "d" * 40)
        self.rows["sample"]["revision"] = "e" * 40
        self.manifest["id"] = "compose"
        self.assertEqual(
            self.run_scan(["pkg/example.py", "pkg/.github/mod-catalog.json"]), 1
        )
        self.assertEqual(self.doc["ecosystem"]["components"], [parent])
        self.doc["ecosystem"]["distribution_plans"] = {
            "test": {"implemented": [], "planned": [], "candidates": [{"id": "graph"}]}
        }
        with self.assertRaises(ValueError):
            audit.check_tasks(self.doc)

    def test_blocked_and_missing(self):
        self.state["blocked"] = [8]
        del self.state["repos"]["sample"]
        self.run_scan([".github/mod-catalog.json", "pkg/example.py"])
        self.assertFalse(self.doc["ecosystem"]["components"])
        del self.rows["sample"]
        with self.assertRaises(ValueError):
            self.run_scan()

    def test_engine_maps_only_changed_subtrees(self):
        self.state["engine_cards"] = {"one": "one-card", "two": "two-card"}
        registry = {
            "entries": [
                {"id": item, "manifest": item + "/mod.json"} for item in ("one", "two")
            ]
        }
        cards = [{"id": i + "-card", "public_surface": True} for i in ("one", "two")]
        self.assertEqual(
            audit.mapped_changes(
                self.state,
                audit.ENGINE,
                registry,
                ["mods/two/worker.py"],
                cards,
                "a" * 40,
            ),
            1,
        )
        self.assertNotIn("source_observation", cards[0])
        self.assertEqual(cards[1]["source_observation"]["revision"], "a" * 40)

    def test_existing_pinned_task_is_not_republished(self):
        self.doc["ecosystem"]["components"].append(
            {
                "id": "sample",
                "public_surface": True,
                "canonical_repository": "https://github.com/vLLM-HUST/sample",
                "repository_visibility": "private",
            }
        )
        self.rows["sample"]["revision"] = "c" * 40
        self.doc["bonus/catalog"]["entries"].append(
            {
                "id": "sample",
                "source": {"repository": "vLLM-HUST/sample", "revision": "c" * 40},
            }
        )
        self.assertEqual(self.run_scan(["new.py", "pyproject.toml"]), 0)
        self.assertNotIn("source_observation", self.doc["ecosystem"]["components"][0])
        self.assertEqual(self.rows["sample"], self.state["repos"]["sample"])

    def test_registry_and_checks(self):
        self.assertEqual(self.run_scan(registry=["one", "new"]), 1)
        self.assertIn(audit.ENGINE, self.state["pending"])
        checks = {
            "total_count": 2,
            "check_runs": [
                {
                    "id": i,
                    "name": name,
                    "app": {"slug": "github-actions"},
                    "conclusion": "success",
                }
                for i, name in enumerate(["tests", "lint"])
            ],
        }
        self.assertTrue(publish.ready(checks))
        checks["check_runs"][0]["conclusion"] = None
        self.assertFalse(publish.ready(checks))
        checks["check_runs"][0]["conclusion"] = "failure"
        with self.assertRaises(ValueError):
            publish.ready(checks)
