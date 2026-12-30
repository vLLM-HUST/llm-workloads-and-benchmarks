"""Bind the original 0.30 KV audit to the archived rejection, not the patch."""

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "website-publication/data"


class Original030DraftAudit(unittest.TestCase):
    def test_archived_envelope(self):
        # draft-envelope-replay-manifest-v1.json, 0.30.0 (upstream Release)
        raw = (DATA / "b0-030-draft-envelope-audit-v1.json").read_bytes()
        self.assertEqual(len(raw), 4324)
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "3dd55ba4b944fa10af1e216da12bcf28802632b86339049a5c4921daceb519ef",  # pragma: allowlist secret
        )
        audit = json.loads(raw)
        rejection = json.loads(
            (
                ROOT
                / "reports/official-b0-030-full-report-20261122-v1/automatic-ft-rejection.json"
            ).read_bytes()
        )
        self.assertEqual(
            audit["companion_seal_sha256"], rejection["companion_original_seal_sha256"]
        )
        self.assertEqual(audit["version"], "0.30.0")
        for path, digest in audit["selected_companion_evidence_sha256"].items():
            if path.startswith("client/raw-work/"):
                self.assertEqual(
                    digest, rejection["selected_companion_evidence_sha256"][path]
                )
        for key, value in rejection["first_counterexample"].items():
            self.assertEqual(audit["first_full_query_advance"][key], value)
        self.assertFalse(audit["necessary_work_certified"])
        self.assertFalse(audit["physical_kernel_reads_observed"])
        counts = audit["row_counts"]
        deps = audit["retained_output_reachability"]
        self.assertEqual(sum(counts.values()), 19342)
        self.assertEqual(
            deps["widened_full_attention_calls"]
            + deps["widened_calls_not_needed_for_retained_output"],
            counts["full_query_advance"],
        )
        repair = json.loads(
            (DATA / "b0-mtp-kv-prefix-repair-v1/report.json").read_bytes()
        )
        arm = repair["versions"][audit["version"]]
        self.assertNotEqual(
            arm["repaired_companion_seal_sha256"], audit["companion_seal_sha256"]
        )
        self.assertFalse(arm["original_release_ft_eligible"])
        for rank in arm["ranks"].values():
            self.assertEqual(rank["widened_rows"], 0)
            self.assertEqual(rank["selected_prefix_rows"], 19324)


if __name__ == "__main__":
    unittest.main()
