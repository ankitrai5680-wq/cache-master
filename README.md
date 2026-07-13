# Cache-Master

[![CI](https://github.com/ankitrai5680-wq/cache-master/actions/workflows/ci.yml/badge.svg)](https://github.com/ankitrai5680-wq/cache-master/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

**Automated prompt-caching middleware for Claude APIs.** Cache-Master sits between your application and the Anthropic Messages API, restructures every payload so Claude's prompt cache actually hits, and reports the dollars it saved you — turn by turn.

Runs **completely offline out of the box**: a bundled simulator faithfully reproduces the API's cache mechanics (prefix hashing, minimum cacheable sizes, the 4-breakpoint limit, 5-minute TTL with refresh-on-read, and real `usage` accounting), so you can see the middleware working before you spend a cent.

```
pip install -r requirements.txt
python demo_runner.py        # watch the savings compound across a 5-turn chat
python test_cache_master.py  # 13 offline tests covering the full pipeline
```

---

## 1. The Problem

Anthropic's prompt caching offers up to a **90% cost reduction** on input tokens: cached reads bill at **$0.30/MTok** instead of the **$3.00/MTok** base rate (Claude 3.5 Sonnet-class pricing). But the feature has sharp edges that silently eat the discount:

| Trap | What happens | Symptom |
|---|---|---|
| **Prefix ordering** | The API renders `tools → system → messages` and caches by *exact byte prefix*. Inject a timestamp, a user ID, or fresh RAG context early in the payload and every byte after it misses. | `cache_read_input_tokens: 0` forever |
| **Minimum cacheable size** | Prefixes under the model minimum (1,024 tokens for Claude 3.5 Sonnet; 2,048–4,096 on newer models) are *silently* not cached. No error. Nothing. | You pay the full rate and never find out why |
| **Rolling history windows** | The classic "keep the last N messages" buffer pops one message per turn — shifting the conversation prefix on **every request** and busting the cache **every turn**. | Bills scale linearly with conversation length |
| **Breakpoint budget** | Only 4 `cache_control` markers are allowed per request. Sprinkling them on volatile mid-history blocks wastes the budget on prefixes that are never re-read. | Random cache misses, hard-to-debug bills |
| **Write premium** | Cache writes cost **1.25×** base ($3.75/MTok). Cache the wrong (constantly changing) content and you pay *more* than not caching at all. | The "optimization" raises the bill |

The result: teams that "turned on caching" routinely see unpredictable invoices because the cache is being invalidated by their own payload assembly code.

## 2. The Solution

Cache-Master makes caching a property of the *middleware*, not of every call site:

1. **Separates static from dynamic.** System personas, tool definitions, and large knowledge documents are normalized into a stable prefix; the rolling chat history renders strictly after it.
2. **Estimates tokens and enforces the minimum.** `cache_control` markers are only attached where the prefix actually clears the model's minimum cacheable size — with a warning telling you exactly how many tokens of stable context you're short when it doesn't.
3. **Spends the 4-breakpoint budget optimally.** One marker pins tools (when they alone clear the minimum), one pins the full static prefix (tools + system + documents), and one rides the newest message for *incremental conversation caching* — each turn re-reads the entire prior conversation at 0.1× and writes only the delta.
4. **Strips misplaced markers.** Any `cache_control` your code (or a well-meaning teammate) left mid-history is removed and re-placed deliberately.
5. **Trims history with hysteresis.** The rolling window cuts in batches, not per-turn, so the conversation prefix stays byte-stable for many turns between trims — and because history renders *after* the static prefix, **a trim can never invalidate the system/knowledge-base cache**.

## 3. System Architecture

```
                          ┌──────────────────────────────────────────────┐
                          │              CACHE-MASTER                    │
 your app                 │                                              │
 ┌─────────┐   messages   │  ┌────────────┐   ┌─────────────────────┐    │
 │ chat UI ├──────────────┼─▶│ Rolling     │   │ CacheMasterProxy    │    │
 │ agent   │   system,    │  │ History     ├──▶│  · normalize        │    │      Anthropic
 │ RAG ... │   documents  │  │ Window      │   │  · separate         │    │      Messages API
 └─────────┘              │  │ (hysteresis │   │    static/dynamic   │    │     ┌───────────┐
      ▲                   │  │  trimming)  │   │  · estimate tokens  ├────┼────▶│ real SDK  │
      │                   │  └────────────┘   │  · place ephemeral  │    │     │    or     │
      │    response +     │                   │    breakpoints (≤4) │    │     │ offline   │
      │    usage          │                   └─────────────────────┘    │     │ simulator │
      │                   │  ┌─────────────────────────────────────┐     │     └─────┬─────┘
      └───────────────────┼──┤ CacheMetrics                        │◀────┼───────────┘
                          │  │  hit rate · token ledger · $$$ ROI  │  usage
                          │  └─────────────────────────────────────┘     │
                          └──────────────────────────────────────────────┘

 Optimized payload layout (render order the API caches by):

   [ 1. TOOLS        ]  stable, sorted deterministically      ─┐
   [ 2. SYSTEM       ]  persona + <document> knowledge blocks  ├─ cached prefix
   [    cache_control ── {"type": "ephemeral"} ]              ─┘
   [ 3. CONVERSATION ]  rolling window, oldest → newest
   [    cache_control on the newest block → incremental caching ]
```

### File map

| File | Role |
|---|---|
| [`cache_master_proxy.py`](cache_master_proxy.py) | The optimization engine: token estimator, model registry (minimums + pricing), breakpoint placement, hysteresis window, `CacheAwareSession` convenience wrapper |
| [`mock_anthropic_client.py`](mock_anthropic_client.py) | Offline simulator of the API's cache: prefix hashing, minimum-size enforcement, 4-breakpoint limit, TTL with refresh-on-read, real `usage` fields |
| [`metrics.py`](metrics.py) | Hit rates, token ledger, dollar ROI vs a no-cache baseline, terminal dashboard renderer |
| [`demo_runner.py`](demo_runner.py) | The 5-turn live demo with the turn-by-turn savings dashboard |
| [`server.py`](server.py) | Optional FastAPI layer so non-Python stacks can use the middleware over HTTP |
| [`test_cache_master.py`](test_cache_master.py) | 13 offline tests (plain `python test_cache_master.py`, also pytest-compatible) |

## 4. Quickstart

```bash
cd cache-master
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python demo_runner.py                       # the show
python test_cache_master.py                 # the proof
uvicorn server:app --port 8135             # optional HTTP layer → /docs
```

### Using it in your code (offline simulator)

```python
from cache_master_proxy import CacheAwareSession
from mock_anthropic_client import MockAnthropicClient
from metrics import CacheMetrics

metrics = CacheMetrics(model="claude-3-5-sonnet-20241022")
session = CacheAwareSession(
    client=MockAnthropicClient(),
    model="claude-3-5-sonnet-20241022",
    system="You are a support analyst. Answer only from the attached documents.",
    static_documents=[{"title": "ops-manual", "text": open("manual.txt").read()}],
    on_usage=metrics.record,
)

response = session.send("What is our refund policy?")
print(response.content[0].text)
print(metrics.render_dashboard())
```

### Switching to the real Claude API

The payloads Cache-Master emits are already valid Messages API requests — swap one line:

```python
import anthropic
session = CacheAwareSession(
    client=anthropic.Anthropic(),   # was: MockAnthropicClient()
    ...
)
```

Everything else — breakpoint placement, the rolling window, metrics — works unchanged, because the real SDK's `usage` object carries the same four fields the simulator produces. For exact (rather than estimated) token counts in production, Anthropic's `client.messages.count_tokens(...)` endpoint is authoritative; note that the ~5% deliberate over-estimate in the bundled estimator is the *safe* direction (see §6).

## 5. Reading the ROI Dashboard

The demo prints a per-turn panel and a final summary. Here's how to read the money:

### Pricing model (Claude 3.5 Sonnet class)

| Token bucket | `usage` field | Rate | Multiplier |
|---|---|---|---|
| Uncached input | `input_tokens` | **$3.00** /MTok | 1.0× (baseline) |
| Cache **write** | `cache_creation_input_tokens` | **$3.75** /MTok | 1.25× |
| Cache **read** | `cache_read_input_tokens` | **$0.30** /MTok | **0.1×** |
| Output | `output_tokens` | $15.00 /MTok | (unaffected by caching) |

The three prompt buckets always sum to the total prompt size — that invariant holds on the real API and in the simulator, and the test suite asserts it.

### The numbers that matter

* **Token hit rate** — share of *all* prompt tokens served from cache. On a knowledge-base workload like the demo, expect 70–90%+ once warm.
* **Baseline vs actual** — the counterfactual bill (every prompt token at $3.00/MTok, i.e. caching off) versus what was actually billed. The delta is your savings.
* **Turn 1 is an investment, not a bug.** The first request pays the 1.25× write premium to pin the static prefix, so turn-1 "savings" are negative (−25% on written tokens). Break-even arrives on the very next request: `1.25× + 0.1× = 1.35×` across two turns vs `2.0×` uncached. Every turn after that is nearly pure profit.
* **Input-cost reduction %** — savings as a share of the baseline *input* bill. This is the number caching actually moves; output tokens cost the same either way, so we report them separately rather than diluting the headline.
* **Projection panel** — the demo extrapolates the measured per-conversation savings to 1k/10k/100k conversations per day. That's the slide for your finance review.

### Worked example (1M tokens each bucket)

```
actual   = 1M×$3.00 + 1M×$3.75 + 1M×$0.30 = $7.05
baseline = 3M×$3.00                        = $9.00
saved    = $1.95   (and the ratio improves as reads outgrow writes)
```

## 6. Design Notes & Guarantees

* **Token estimation is deliberately ~5–8% high.** Over-estimating can only cause a harmless no-op marker on a too-short prefix; *under*-estimating would withhold a marker from a prefix that would have cached — forfeiting the whole 90% discount. We fail in the cheap direction. (`tiktoken` is intentionally not used: it's OpenAI's tokenizer, undercounts Claude tokens by ~15–20%, and fetches its BPE files over the network on first use.)
* **Model minimums are enforced, not assumed.** The registry ships per-family minimum cacheable sizes (1,024 tokens for Sonnet 3.5/4.5-class, 2,048 for Sonnet 4.6-class, 4,096 for Opus 4.x / Haiku 4.5). Unknown model IDs fall back to conservative defaults instead of crashing.
* **Deterministic serialization everywhere.** Tools are sorted by name and hashed with `sort_keys=True` — unordered tool lists are a classic silent cache invalidator.
* **The 20-block lookback window is handled.** If a single request appends more content blocks than the API's breakpoint lookback can scan, the proxy drops an intermediate marker so the final breakpoint can always find the previous cache entry.
* **The mock is a simulator, not a parody.** TTL expiry, refresh-on-read, minimum-size silent ignores, the 4-marker limit, and byte-prefix invalidation all behave as documented — which is why the test suite can prove statements like *"a history trim busts the conversation cache but never the knowledge-base cache."*

### Known limitations

* The estimator is heuristic; production-grade billing dashboards should reconcile against the real `usage` fields (Cache-Master's metrics already consume those directly, so the reconciliation is automatic once you're on the live API).
* The simulator prices and minimums are a snapshot; check [Anthropic's pricing page](https://platform.claude.com/docs/en/pricing) and prompt-caching docs when onboarding a new model, and add a `ModelProfile` entry for it.
* `cache_control` TTL defaults to the API's 5-minute ephemeral cache. The optional `"1h"` TTL doubles the write premium (2× base) — it only pays off for prefixes re-read across long idle gaps, so it's opt-in.

## 7. FAQ

**Q: Why does turn 1 show negative savings?**
Because that's the truth. Cache writes cost 1.25× base; the discount is earned on subsequent reads. Any tool that shows turn-1 savings is lying to you.

**Q: Can I use this with tools / function calling?**
Yes — pass `tools=[...]` to `CacheMasterProxy.optimize()` or `CacheAwareSession`. Tool definitions render first in the prefix, get sorted deterministically, and earn their own breakpoint when they alone clear the model minimum.

**Q: What if my static context is under the minimum?**
Cache-Master withholds the marker (it would be a silent no-op anyway) and emits a warning telling you how many tokens short you are. The fix is real: move more stable content — few-shot examples, policies, schemas — into the static prefix.

**Q: Does trimming history ever bust my knowledge-base cache?**
No. That's the architectural point: history renders *after* the static prefix, so no history mutation can invalidate it. The test suite asserts this property directly (`test_trim_busts_conversation_cache_but_not_static_cache`).

---

*Cache-Master is an educational/operational reference implementation. Pricing figures reflect the Claude 3.5 Sonnet-class rate card ($3.00/MTok input, $3.75/MTok cache write, $0.30/MTok cache read, $15.00/MTok output); the model registry in `cache_master_proxy.py` is the single place to update rates and minimums for newer models.*
