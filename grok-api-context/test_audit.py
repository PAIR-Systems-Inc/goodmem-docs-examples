"""Audit the published pilot and prove tampering is detected."""

import json
import unittest
from pathlib import Path

import audit


class AuditTest(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).parent / "results" / "pilot.jsonl"
        self.log = [json.loads(line) for line in source.read_text().splitlines()]

    def test_reconstruct(self):
        summary = audit.summarize(audit.verify(self.log))
        published = Path(__file__).parent / "results" / "summary.json"
        self.assertEqual(summary, json.loads(published.read_text()))

    def test_reject_missing_record(self):
        del self.log[3]
        with self.assertRaises(ValueError):
            audit.verify(self.log)

    def test_reject_changed_rate(self):
        self.log[1]["cost_usd"] = "0"
        with self.assertRaises(ValueError):
            audit.verify(self.log)

    def test_reject_changed_prompt_hash(self):
        self.log[1]["prompt_sha256"] = "bad"
        with self.assertRaises(ValueError):
            audit.verify(self.log)


if __name__ == "__main__":
    unittest.main()
