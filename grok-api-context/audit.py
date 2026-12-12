"""Offline audit of published pilot. No network or model credentials needed."""

import argparse
import hashlib
import json
import statistics
from decimal import Decimal
from pathlib import Path

import benchmark as b

ARMS = ("full", "compact")
RATE = {"uncached": Decimal(2), "cached": Decimal("0.50"), "output": Decimal(6)}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def tariff(turn):
    """Check against Grok 4.7's published short-context tariff, 2026-12-12."""
    x = turn["input_tokens"]
    cached = turn["cached_input_tokens"]
    y = turn["output_tokens"]
    require(0 <= cached <= x < 200_000 and y >= 0, "Usage outside short-context range")
    require(x + y == turn["total_tokens"], "Input and output do not add up")
    return ((x - cached) * RATE["uncached"] + cached * RATE["cached"] + y * RATE["output"]) / 1_000_000


def verify(log):
    require(log[0]["event"] == "start" and log[-1]["event"] == "complete", "Incomplete log")
    header, *turns, trailer = log
    source_hash = hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest()
    require(header["script_sha256"] == source_hash, "Pilot runner changed")
    require(header["data_sha256"] == b.SHA256, "Data mismatch")
    require(header["model_settings"] == b.make_payload([]), "Model settings changed")
    require(header["mode"] == "run" and header["store"] != "local", "Expected a live pilot")
    require(len(turns) == header["repeats"] * len(b.CASES) * 6, "Missing or extra turn")
    rows = b.load_rows()
    reports = {y: b.report(rows, y) for y in b.YEARS}
    iterator = iter(turns)
    spent = Decimal(0)
    for rep in range(header["repeats"]):
        for i, case in enumerate(b.CASES):
            for arm in ARMS if (rep + i) % 2 == 0 else reversed(ARMS):
                trial = b.digest(f"{header['seed']}-{rep}-{i}-{arm}")[:10]
                replies, receipts, store = [], {}, b.Local()
                for j, gold in enumerate(b.oracle(rows, case)):
                    row = next(iterator)
                    require((row["rep"], row["metric"], row["arm"], row["turn"], row["trial"]) ==
                            (rep, case[0], arm, j + 1, trial), "Unexpected trial order or identifier")
                    require(row["model"] == b.MODEL and row["provider"].lower() == "xai", "Model drift")
                    messages = b.prompt(case, j, reports, replies, arm, store, receipts, trial)
                    require(row["prompt_sha256"] == b.digest(json.dumps(messages, sort_keys=True)),
                            "Prompt mismatch")
                    correct = row["finish_reason"] == "stop" and b.score(row["answer"], gold)
                    require(row["expected"] == gold and row["correct"] == correct, "Score mismatch")
                    cost = Decimal(row["cost_usd"])
                    require(cost == tariff(row), "Billed amount differs from pinned Grok 4.7 tariff")
                    require(cost <= b.reserve(b.make_payload(messages)), "Charge exceeded reserve")
                    spent += cost
                    require(spent == Decimal(row["cumulative_usd"]), "Ledger mismatch")
                    replies.append(row["answer"] or "{}")
    require(spent == Decimal(trailer["model_spend_usd"]) <= Decimal(header["budget_usd"]),
            "Budget or ledger mismatch")
    return turns


def stats(turns):
    n = len(turns)
    correct = sum(t["correct"] for t in turns)
    usd = sum(Decimal(t["cost_usd"]) for t in turns)
    return {
        "turns": n, "exact": correct, "cost_usd": str(usd),
        "cost_per_exact_usd": round(float(usd / correct), 8) if correct else None,
        "median_turn_ms": round(statistics.median(t["elapsed_ms"] for t in turns), 3),
        "context_ms": round(sum(t["context_ms"] for t in turns), 3),
        "elapsed_ms": round(sum(t["elapsed_ms"] for t in turns), 3),
        **{k: sum(t[k] for t in turns) for k in
           ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")},
    }


def summarize(turns):
    per_arm = {}
    pairs = {}
    for arm in ARMS:
        trials = {}
        subset = [t for t in turns if t["arm"] == arm]
        for t in subset:
            trials.setdefault((t["rep"], t["metric"]), []).append(t)
        per_arm[arm] = stats(subset)
        elapsed = []
        perfect = 0
        for trial, group in trials.items():
            values = stats(group)
            pairs.setdefault(trial, {})[arm] = values
            elapsed.append(values["elapsed_ms"])
            perfect += values["exact"] == 3
        per_arm[arm].update({"three_correct": perfect, "conversations": len(trials),
                             "median_conversation_ms": round(statistics.median(elapsed), 3)})
    counts = {}
    for k in ("cost_usd", "input_tokens", "total_tokens", "elapsed_ms"):
        wins = sum(float(p["compact"][k]) < float(p["full"][k]) for p in pairs.values())
        counts[k] = {"pairs_lower": wins, "pairs": len(pairs),
                     "aggregate_pct_reduction": round(100 * (1 - float(per_arm["compact"][k]) /
                                                             float(per_arm["full"][k])), 3)}
    misses = [{k: r[k] for k in ("rep", "metric", "turn", "arm", "answer", "expected", "finish_reason")}
              for r in turns if not r["correct"]]
    return {"overall": per_arm, "compact_vs_full": counts,
            "by_turn": {str(n): {a: stats([t for t in turns if t["turn"] == n and t["arm"] == a])
                                 for a in ARMS} for n in (1, 2, 3)},
            "by_pass": {str(rep): {a: stats([t for t in turns if t["rep"] == rep and t["arm"] == a])
                                   for a in ARMS} for rep in sorted({t["rep"] for t in turns})},
            "misses": misses}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path, nargs="?", default=Path("results/pilot.jsonl"))
    args = parser.parse_args()
    entries = [json.loads(line) for line in args.file.read_text().splitlines()]
    print(json.dumps(summarize(verify(entries)), indent=2))
