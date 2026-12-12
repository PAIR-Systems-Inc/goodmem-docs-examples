"""Census follow-ups with full history versus exact GoodMem receipt recall."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from uuid import UUID

DATA = Path(__file__).with_name("data") / "NST-EST2025-ALLDATA.csv"
SOURCE = "https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/state/totals/" + DATA.name
SHA256 = "92188e29cb0a67dcf95afa7d6c47359409782f086478b70ea4128eb70e223ca9"
FIELDS = {
    "population_change": "NPOPCHG_", "births": "BIRTHS", "deaths": "DEATHS",
    "natural_change": "NATURALCHG", "net_domestic_migration": "DOMESTICMIG",
    "net_international_migration": "INTERNATIONALMIG",
}
CASES = (
    ("net_domestic_migration", "Florida", "Texas"),
    ("net_international_migration", "California", "New York"),
    ("natural_change", "North Carolina", "South Carolina"),
    ("population_change", "Arizona", "Nevada"),
)
MODEL = "x-ai/grok-4.7"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
LIMIT = 1024
YEARS = (2024, 2025)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_rows():
    data = DATA.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Census snapshot hash mismatch")
    rows = {
        row["NAME"]: dict(row, line=n)
        for n, row in enumerate(csv.DictReader(io.StringIO(data.decode("utf-8"))), 2)
        if row["SUMLEV"] == "040" and row["STATE"] not in ("11", "72")
    }
    if len(rows) != 50:
        raise ValueError("Expected 50 states")
    return rows


def report(rows, year):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["source_line", "state", *FIELDS])
    for name, row in rows.items():
        writer.writerow([row["line"], name, *(row[col + str(year)] for col in FIELDS.values())])
    return buf.getvalue()


def project(table, states):
    """Select requested rows. The filter does no arithmetic or ranking."""
    lines = table.splitlines()
    selected = [row for row in lines[1:] if row.split(",")[1] in states]
    if len(selected) != len(states):
        raise ValueError("Missing or duplicate state in retrieved report")
    return "\n".join([lines[0], *selected, ""])


def questions(case):
    metric, a, b = case
    return [
        f"For {y}, which state had the highest {metric}? Give its exact value and CSV source_line. "
        'Output only JSON {"state":string,"value":integer,"line":integer}.'
        for y in YEARS
    ] + [
        f"Compare the year-over-year changes in {metric} for {a} (A) and {b} (B). "
        "Compute 2025 minus 2024 for each, then A's change minus B's change. Preserve signs. "
        "Cite the original CSV source_line for each state. Output only JSON "
        '{"a_change":integer,"b_change":integer,"gap":integer,"a_line":integer,"b_line":integer}.'
    ]


def oracle(rows, case):
    """Gold labels from raw Census fields, never injected into a live prompt."""
    metric, a, b = case
    col = FIELDS[metric]
    answers = []
    for y in YEARS:
        key = col + str(y)
        winner = max(rows, key=lambda state: int(rows[state][key]))
        answers.append(dict(state=winner, value=int(rows[winner][key]), line=rows[winner]["line"]))
    a_change, b_change = (int(rows[n][col + "2025"]) - int(rows[n][col + "2024"]) for n in (a, b))
    return answers + [dict(a_change=a_change, b_change=b_change, gap=a_change - b_change,
                           a_line=rows[a]["line"], b_line=rows[b]["line"])]


def score(reply, expected):
    try:
        answer = json.loads(reply)
    except (TypeError, ValueError):
        return False
    return answer == expected and all(type(answer[k]) is type(v) for k, v in expected.items())


def http(url, body=None, headers=None):
    headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers)
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} at {url.split('?')[0]}") from None


class GoodMem:
    """Use only the disposable loopback service started by fixture.sh."""
    def __init__(self, url):
        if not re.fullmatch(r"http://127\.0\.0\.1:\d+", url):
            raise ValueError("Expected ephemeral loopback URL")
        self.base = url + "/v1/"
        self.headers = {}
        for _ in range(100):
            try:
                self.version = self.call("system/info")["version"]
                break
            except (OSError, RuntimeError):
                time.sleep(1)
        else:
            raise TimeoutError("GoodMem did not start")
        self.headers = {"x-api-key": self.call("system/init", {})["rootApiKey"]}
        embedder = self.call("embedders", {
            "displayName": "Local fixture", "providerType": "OPENAI",
            "endpointUrl": "http://probe:8089/v1", "modelIdentifier": "fixture-token-counts",
            "dimensionality": 384, "distributionType": "DENSE",
            "credentials": {"kind": "CREDENTIAL_KIND_API_KEY", "apiKey": {"inlineSecret": "unused"}},
        })
        self.space = self.call("spaces", {
            "name": "census",
            "spaceEmbedders": [{"embedderId": embedder["embedderId"], "defaultRetrievalWeight": 1.0}],
            "defaultChunkingConfig": {"recursive": {
                "chunkSize": 512, "chunkOverlap": 0,
                "keepStrategy": "KEEP_END", "lengthMeasurement": "CHARACTER_COUNT",
            }},
        })["spaceId"]

    def call(self, path, body=None):
        return http(self.base + path, body, self.headers)

    def save(self, year, table):
        memory = self.call("memories", {
            "spaceId": self.space, "contentType": "text/plain", "originalContentB64": base64.b64encode(table.encode()).decode(),
            "metadata": {"year": year, "source": SOURCE, "sha256": digest(table)},
        })
        return str(UUID(memory["memoryId"]))

    def read(self, key):
        item = self.call(f"memories/{key}?includeContent=true")
        if item["memoryId"] != key or item["spaceId"] != self.space:
            raise ValueError("Unexpected memory identity")
        return base64.b64decode(item["originalContent"], validate=True).decode()


class Local:
    """Free control to separate row projection from the storage mechanism."""
    version = "local"
    def __init__(self):
        self.values = {}

    def save(self, year, table):
        self.values[year] = table
        return year

    def read(self, key):
        return self.values[key]


def prompt(case, turn, reports, replies, arm, store, receipts, trial):
    questions_for_case = questions(case)
    messages = [{"role": "system", "content": (
        f"Session {trial}. You are checking the Census Bureau's Vintage 2025 annual estimates. "
        "These are 50-state extracts. All numbers are counts of people. Use only the evidence "
        "provided. Give an exact JSON object. Do not include code fences or prose."
    )}]
    for i in range(turn + 1):
        text = questions_for_case[i]
        if i < 2:
            year = YEARS[i]
            if arm == "full" or turn == i:
                text += f"\n{year} report:\n" + reports[year]
                if arm == "compact":
                    receipts[year] = store.save(year, reports[year]), digest(reports[year])
            else:
                text += f"\n{year} report archived."
        elif arm == "compact":
            for year, (key, expected_hash) in receipts.items():
                old = store.read(key)
                if digest(old) != expected_hash:
                    raise ValueError(f"GoodMem report did not match saved bytes for {year} (got {len(old)} chars).")
                text += f"\n{year} report, named states:\n" + project(old, case[1:])
        messages.append({"role": "user", "content": text})
        if i < turn:
            messages.append({"role": "assistant", "content": replies[i]})
    return messages


def make_payload(messages):
    return {
        "model": MODEL, "messages": messages, "temperature": 0, "max_tokens": LIMIT,
        "reasoning": {"effort": "low", "exclude": True},
        "response_format": {"type": "json_object"},
        "provider": {
            "only": ["xai"], "allow_fallbacks": False,
            "max_price": {"prompt": 2, "completion": 6},
        },
    }


def reserve(payload):
    # Each ASCII byte as a token, plus generous framing and reasoning headroom.
    size = len(json.dumps(payload).encode())
    if size > 20000:
        raise ValueError("Unexpectedly large request")
    return Decimal((size + 4096) * 2 + 2 * LIMIT * 6) / 1_000_000


def parse_response(response):
    usage = response["usage"]
    choice = response["choices"][0]
    cost = Decimal(str(usage["cost"]))
    if not cost.is_finite() or cost < 0:
        raise ValueError("Invalid provider charge")
    answer = choice["message"].get("content") or ""
    return {
        "model": response["model"], "provider": response["provider"],
        "input_tokens": usage["prompt_tokens"],
        "cached_input_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "output_tokens": usage["completion_tokens"],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "total_tokens": usage["total_tokens"],
        "cost_usd": str(cost), "finish_reason": choice["finish_reason"], "answer": answer,
    }


def measure(args, sink):
    rows = load_rows()
    reports = {year: report(rows, year) for year in YEARS}
    live = args.mode == "run"
    key = os.environ.get("OPENROUTER_API_KEY")
    if live and not (key and args.fixture_url):
        raise ValueError("Use fixture.sh with OPENROUTER_API_KEY to run a paid pilot")
    store = GoodMem(args.fixture_url) if args.fixture_url else Local()
    seed = secrets.token_hex(6) if live else "preflight"
    spent = Decimal(0)

    def emit(data):
        print(json.dumps(data, sort_keys=True), file=sink, flush=True)

    emit({"event": "start", "mode": args.mode, "repeats": args.repeats, "seed": seed,
          "timestamp": datetime.now(timezone.utc).isoformat(), "store": store.version,
          "data_sha256": SHA256, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "budget_usd": str(args.budget_usd), "model_settings": make_payload([]) if live else None})
    for rep in range(args.repeats):
        for index, case in enumerate(CASES):
            answers = oracle(rows, case)
            arms = ("full", "compact") if (index + rep) % 2 == 0 else ("compact", "full")
            for arm in arms:
                trial = digest(f"{seed}-{rep}-{index}-{arm}")[:10]
                replies, receipts, control_receipts, control = [], {}, {}, Local()
                for turn, expected in enumerate(answers):
                    start = time.perf_counter()
                    messages = prompt(case, turn, reports, replies, arm, store, receipts, trial)
                    build_ms = (time.perf_counter() - start) * 1000
                    if arm == "compact":
                        same = prompt(case, turn, reports, replies, arm, control, control_receipts, trial)
                        if messages != same:
                            raise ValueError("Local projection and GoodMem disagree")
                    payload = make_payload(messages)
                    data = {
                        "event": "turn", "rep": rep, "metric": case[0], "turn": turn + 1,
                        "arm": arm, "trial": trial, "expected": expected, "context_ms": round(build_ms, 3),
                        "prompt_sha256": digest(json.dumps(messages, sort_keys=True)),
                        "content_bytes": sum(len(m["content"].encode()) for m in messages),
                        "request_reserve_usd": str(reserve(payload)),
                    }
                    if live:
                        if spent + reserve(payload) > args.budget_usd:
                            raise RuntimeError("Insufficient remaining budget for next request")
                        start = time.perf_counter()
                        response = http(ENDPOINT, payload, {"Authorization": "Bearer " + key})
                        api_ms = (time.perf_counter() - start) * 1000
                        metrics = parse_response(response)
                        spent += Decimal(metrics["cost_usd"])
                        correct = metrics["finish_reason"] == "stop" and score(metrics["answer"], expected)
                        emit({**data, **metrics, "correct": correct, "api_ms": round(api_ms, 3),
                              "elapsed_ms": round(api_ms + build_ms, 3), "cumulative_usd": str(spent)})
                        if metrics["provider"].lower() != "xai" or not metrics["model"].startswith(MODEL):
                            raise RuntimeError("Unexpected provider or model")
                        if spent > args.budget_usd or Decimal(metrics["cost_usd"]) > reserve(payload):
                            raise RuntimeError("Unexpected bill, stopping")
                        replies.append(metrics["answer"] or "{}")
                    else:
                        # Test-only deterministic reply. Never count as a model answer.
                        replies.append(json.dumps(expected, separators=(",", ":")))
                        emit(data)
    emit({"event": "complete", "model_spend_usd": str(spent)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "run"))
    parser.add_argument("--fixture-url", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--budget-usd", type=Decimal, default=Decimal(0))
    args = parser.parse_args()
    if args.mode == "run" and not (args.budget_usd.is_finite() and 0 < args.budget_usd <= 2):
        parser.error("Set a per-invocation budget above zero and at most 2 USD")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as sink:
        measure(args, sink)


if __name__ == "__main__":
    main()
