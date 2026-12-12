import json
import unittest

import benchmark as b


class TestCensus(unittest.TestCase):
    def setUp(self):
        self.rows = b.load_rows()
        self.reports = {year: b.report(self.rows, year) for year in b.YEARS}

    def test_snapshot_and_component_identities(self):
        self.assertEqual(len(self.rows), 50)
        for row in self.rows.values():
            for year in b.YEARS:
                y = str(year)
                self.assertEqual(int(row["POPESTIMATE" + y]) - int(row["POPESTIMATE" + str(year - 1)]),
                                 int(row["NPOPCHG_" + y]))
                self.assertEqual(int(row["BIRTHS" + y]) - int(row["DEATHS" + y]), int(row["NATURALCHG" + y]))
                self.assertEqual(int(row["DOMESTICMIG" + y]) + int(row["INTERNATIONALMIG" + y]),
                                 int(row["NETMIG" + y]))

    def test_gold_fixtures(self):
        gaps = [-17126, -8480, 501, -23136]
        leaders = [("Texas", "North Carolina"), ("Texas", "Florida"),
                   ("Texas", "Texas"), ("Texas", "Texas")]
        for i, case in enumerate(b.CASES):
            gold = b.oracle(self.rows, case)
            self.assertEqual(gold[-1]["gap"], gaps[i])
            self.assertEqual(tuple(g["state"] for g in gold[:2]), leaders[i])

    def test_compaction(self):
        for case in b.CASES:
            mem, receipts = b.Local(), {}
            for turn in range(3):
                args = (case, turn, self.reports, ["reply"] * turn)
                full = b.prompt(*args, "full", None, {}, "run")
                compact = b.prompt(*args, "compact", mem, receipts, "run")
                if turn == 0:
                    self.assertEqual(compact, full)
                if turn == 1:
                    self.assertEqual(compact[-1], full[-1])
                if turn == 2:
                    self.assertTrue(compact[-1]["content"].startswith(full[-1]["content"]))
                    for year in b.YEARS:
                        self.assertIn(self.reports[year], str(full[2 * (year - 2024) + 1]["content"]))
                        projected = b.project(self.reports[year], case[1:])
                        self.assertIn(projected, compact[-1]["content"])
                        self.assertEqual(len(projected.splitlines()), 3)
                        self.assertNotIn(self.reports[year], json.dumps(compact).replace("\\n", "\n"))

    def test_corrupt_receipt(self):
        mem, receipts = b.Local(), {}
        args = ("compact", mem, receipts, "run")
        for turn in range(2):
            b.prompt(b.CASES[0], turn, self.reports, ["reply"] * turn, *args)
        mem.values[2024] = mem.values[2024].rstrip()
        with self.assertRaises(ValueError):
            b.prompt(b.CASES[0], 2, self.reports, ["reply"] * 2, *args)

    def test_fail_closed_scoring(self):
        target = {"line": 1}
        for invalid in ('{"line": true}', '{"line": 1.0}', '{"line": "1"}', "1", "", "{}", None):
            self.assertFalse(b.score(invalid, target))
        self.assertTrue(b.score('{"line": 1}', target))

    def test_budget_guard(self):
        small = b.make_payload([{"role": "user", "content": "short"}])
        self.assertGreater(b.reserve(small), b.Decimal("0.006"))
        self.assertEqual(small["provider"]["only"], ["xai"])
        self.assertFalse(small["provider"]["allow_fallbacks"])
        with self.assertRaises(ValueError):
            b.reserve({"messages": "a" * 30000})

    def test_cost_and_cache(self):
        sample = {
            "model": b.MODEL, "provider": "xAI",
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 80, "total_tokens": 5080,
                      "prompt_tokens_details": {"cached_tokens": 4000},
                      "completion_tokens_details": {"reasoning_tokens": 20},
                      "cost": 0.00448},
        }
        usage = b.parse_response(sample)
        self.assertEqual(usage["cost_usd"], "0.00448")
        self.assertEqual(usage["cached_input_tokens"], 4000)
        self.assertEqual(usage["output_tokens"], 80)
        del sample["usage"]["cost"]
        with self.assertRaises(KeyError):
            b.parse_response(sample)


if __name__ == "__main__":
    unittest.main()
