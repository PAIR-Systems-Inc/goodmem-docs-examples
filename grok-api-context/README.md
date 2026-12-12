# Grok 4.7 and two ways to handle a Census follow-up

This small test gives Grok two annual state reports and a follow-up question. The full-history version keeps both reports in the conversation. The compact version stores the originals in GoodMem, then loads the rows requested in the follow-up. Each report is sent in full on its first appearance in both versions.

## Verify the published run for free

Python 3.10 or later is sufficient. Run these commands from this directory.

```sh
python3 -m unittest -v
python3 audit.py
```

The [audit](audit.py) replays the prompts offline with the recorded replies and checks them against SHA-256 hashes. It recomputes the answer key and score for each turn, checks that every pair is present and adds up the model bill independently using the December 12, 2026 rates. It rejects incomplete logs and unexpected prices. If you change the runner or rates, keep the original files to verify this run.

- [Turn records](results/pilot.jsonl) contain the exact responses, including incorrect or incomplete replies, plus prompt hashes, token counts, timing and costs. The first line pins settings and the last line closes the ledger.
- [Summary](results/summary.json) contains per-arm, per-turn and per-pass figures. The denominator for cost per correct answer includes only correct turns. All model charges, including any failures, count toward the numerator.
- [Preflight](results/preflight.jsonl) used scripted answers to verify storage. It contains no model results.

## Run a fresh experiment

```sh
# Local data and prompt checks. No network, credentials or model charges.
python3 benchmark.py preflight --output results/local.jsonl

# Verify the GoodMem round trip. Docker Compose may download pinned container images.
sh fixture.sh preflight --output results/another-preflight.jsonl

# Paid. Set OPENROUTER_API_KEY in your environment before running.
sh fixture.sh run --repeats 3 --budget-usd 2 --output results/repeat.jsonl
python3 audit.py results/repeat.jsonl
```

Each output path must be new. The paid command sends public Census extracts and the model's previous JSON replies to Grok through OpenRouter. It pins the xAI provider and disables fallback. It checks a conservative per-call reserve against remaining funds before each request. The limit applies to one invocation. No automatic retries occur. Check the provider's account ledger before restarting an interrupted run.

The shell script starts a new Compose project for each run. PostgreSQL and the test embedder stay on the internal network. The GoodMem REST port is bound to a dynamic loopback port. The runner initializes this new instance and the shell script removes that project's containers and volumes on exit. The fixture uses a deterministic token-hash embedding service because the experiment uses exact reads by ID. Embedding quality and semantic search are outside its scope.

## Data and scoring

The [U.S. Census Bureau release](https://www.census.gov/data/tables/time-series/demo/popest/2020s-state-total.html) includes the [original CSV](https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/state/totals/NST-EST2025-ALLDATA.csv) and [field definitions](https://www2.census.gov/programs-surveys/popest/technical-documentation/file-layouts/2020-2025/NST-EST2025-ALLDATA.pdf). The bundled snapshot is Vintage 2025, released January 2026. SHA-256 is `92188e29cb0a67dcf95afa7d6c47359409782f086478b70ea4128eb70e223ca9`.

The runner extracts records with `SUMLEV=040` and excludes the District of Columbia and Puerto Rico to keep all 50 states. Source lines count the CSV header as line 1. The years refer to the Census annual reporting periods ending around July 1. For example, 2025 birth and migration counts cover July 1, 2024 through June 30, 2025. Each annual extract retains total population change, births, deaths, natural change and net domestic and international migration.

Four conversations cover these measures and state pairs.

- Net domestic migration in Florida and Texas
- Net international migration in California and New York
- Natural change in North Carolina and South Carolina
- Population change in Arizona and Nevada

The first two turns ask for the highest value across all 50 states in 2024 and then 2025, with the state's name and original source line. The third turn names two states and asks for both signed annual differences, the signed gap between those differences and both source lines. Exact JSON values and integer types are required. A wrong source line, incomplete model response or malformed JSON fails the turn.

## What changes between the two arms

The questions, source extracts, settings and conversation order within each task are fixed. The arm that goes first alternates by task and pass. Each conversation has a fresh short identifier. Assistant replies carry forward within that conversation. Those replies and identifiers may differ across arms.

The full-history baseline appends new information once, preserving the previous prompt prefix for caching. In the compact arm the application archives an annual report through [GoodMem memory creation](https://docs.goodmem.ai/docs/reference/api-reference/rest/memories/createMemory/) with `originalContentB64` to preserve exact bytes, including the terminal newline. On later turns it replaces earlier reports with short receipts. For the third turn the application [reads both originals by ID](https://docs.goodmem.ai/docs/reference/api-reference/rest/memories/getMemory/), checks the bytes against SHA-256 and selects the two named states. The application has the requested state names from the structured task. It does no model-assisted routing or arithmetic before presenting the rows.

Every compact prompt is checked against the same projection using a Python dictionary. An in-process store produces the same prompt. The experiment measures the effect of context selection with GoodMem as the backing store. A spreadsheet, SQL query or another durable store could also implement this policy. The experiment cannot establish a competitive retrieval advantage or the result on arbitrary documents. Four fixed conversations repeated three times provide twelve distinct questions.

## Accounting

The model is [Grok 4.7 via OpenRouter](https://openrouter.ai/x-ai/grok-4.7), using the Chat Completions endpoint. The runner requests low reasoning effort, temperature zero, a JSON object and a 1,024-token output limit. The replies may vary across trials.

The runner records [OpenRouter's billed cost](https://openrouter.ai/docs/cookbook/administration/usage-accounting). The audit prices uncached input at $2, cached input at $0.50 and output at $6 per million tokens, following [Grok's pricing](https://docs.grok.com/developers/pricing) for requests below 200,000 input tokens. Cached tokens are part of input. Reasoning tokens are part of output. Neither is added twice. The fee excludes local compute, storage, embedding infrastructure and any account funding fees.

Elapsed time includes prompt preparation, any local GoodMem writes and reads, and the model request. It excludes starting the fixture, local parity checks and evaluation. Measurements reflect a single client with sequential calls and an uncontrolled provider cache. Differences in network conditions, model reasoning and cache hits affect both cost and latency.
