"""
Cache-Master :: Offline Test Suite
===================================

Zero-dependency, assert-based tests covering the proxy engine, the simulated
cache, the rolling window, and the end-to-end session pipeline.

Run it:

    python test_cache_master.py

Every test runs fully offline. Also compatible with pytest
(`pytest test_cache_master.py`) since each test is a plain `test_*` function.
"""

from __future__ import annotations

import traceback

from cache_master_proxy import (
    DEFAULT_MODEL,
    CacheAwareSession,
    CacheMasterProxy,
    ClaudeTokenEstimator,
    RollingHistoryWindow,
    get_model_profile,
)
from metrics import CacheMetrics
from mock_anthropic_client import MockAnthropicClient, TooManyBreakpointsError


class FakeClock:
    """Deterministic time source so TTL expiry can be tested instantly."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _big_text(words: int = 1500) -> str:
    """Deterministic filler comfortably above every cache minimum."""
    vocabulary = [
        "retention", "policy", "ingestion", "pipeline", "customer", "billing",
        "escalation", "severity", "compliance", "encryption", "warehouse",
        "analytics",
    ]
    return " ".join(vocabulary[i % len(vocabulary)] for i in range(words))


def _small_text() -> str:
    return "You are a terse assistant."


# ---------------------------------------------------------------------------
# Token estimator
# ---------------------------------------------------------------------------

def test_estimator_sanity() -> None:
    est = ClaudeTokenEstimator()
    assert est.estimate_text("") == 0
    assert est.estimate_text("hello") >= 1
    short = est.estimate_text("one two three")
    long = est.estimate_text("one two three " * 50)
    assert long > short, "longer text must estimate more tokens"
    big = est.estimate_text(_big_text())
    assert big >= 1024, f"filler text should clear the 1,024 minimum, got {big}"


# ---------------------------------------------------------------------------
# Proxy: breakpoint placement
# ---------------------------------------------------------------------------

def test_optimize_places_breakpoints_on_large_static_prefix() -> None:
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    payload, report = proxy.optimize(
        messages=[{"role": "user", "content": "What is the retention policy?"}],
        system=_big_text(),
    )
    locations = {bp.location for bp in report.breakpoints}
    assert "system" in locations, f"expected a system breakpoint, got {locations}"
    assert "conversation" in locations
    # The marker must physically sit on the last system block...
    assert payload["system"][-1].get("cache_control") == {"type": "ephemeral"}
    # ...and on the last content block of the last message.
    last_block = payload["messages"][-1]["content"][-1]
    assert last_block.get("cache_control") == {"type": "ephemeral"}
    assert report.static_cached


def test_optimize_withholds_markers_below_minimum() -> None:
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    payload, report = proxy.optimize(
        messages=[{"role": "user", "content": "hi"}],
        system=_small_text(),
    )
    assert not report.breakpoints, "sub-minimum prefix must get zero markers"
    assert report.warnings, "a warning should explain the withheld marker"
    assert "cache_control" not in payload["system"][-1]
    assert "cache_control" not in payload["messages"][-1]["content"][-1]


def test_optimize_strips_misplaced_markers_and_replaces_them() -> None:
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    messy_history = [
        {"role": "user", "content": [
            {"type": "text", "text": "first question",
             "cache_control": {"type": "ephemeral"}},  # misplaced: mid-history
        ]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "first answer",
             "cache_control": {"type": "ephemeral"}},  # misplaced: mid-history
        ]},
        {"role": "user", "content": "second question"},
    ]
    payload, report = proxy.optimize(messages=messy_history, system=_big_text())
    assert report.stripped_markers == 2
    # Mid-history blocks must be clean now; only the final block carries one.
    assert "cache_control" not in payload["messages"][0]["content"][0]
    assert "cache_control" not in payload["messages"][1]["content"][0]
    assert "cache_control" in payload["messages"][-1]["content"][-1]


def test_optimize_never_exceeds_breakpoint_budget() -> None:
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    big_tool = {
        "name": "search_kb",
        "description": _big_text(900),
        "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
    }
    payload, report = proxy.optimize(
        messages=[{"role": "user", "content": ["block"] and [{"type": "text", "text": "q"}]}],
        system=_big_text(),
        tools=[big_tool],
    )
    assert len(report.breakpoints) <= CacheMasterProxy.MAX_BREAKPOINTS
    marker_count = 0
    for tool in payload.get("tools", []):
        marker_count += "cache_control" in tool
    for block in payload.get("system", []):
        marker_count += "cache_control" in block
    for message in payload["messages"]:
        for block in message["content"]:
            marker_count += "cache_control" in block
    assert marker_count == len(report.breakpoints) <= 4


# ---------------------------------------------------------------------------
# Mock client: cache mechanics
# ---------------------------------------------------------------------------

def _optimized_request(question: str, history: list | None = None) -> dict:
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    messages = list(history or []) + [{"role": "user", "content": question}]
    payload, _report = proxy.optimize(messages=messages, system=_big_text())
    return payload


def test_mock_cache_write_then_read() -> None:
    client = MockAnthropicClient()

    # Turn 1: cold cache — everything is a write, nothing is read.
    first = client.messages.create(**_optimized_request("what is the policy?"))
    u1 = first.usage
    assert u1.cache_read_input_tokens == 0, "cold cache cannot be read"
    assert u1.cache_creation_input_tokens > 0, "breakpoints must write entries"

    # Turn 2: identical static prefix + grown history — the whole previous
    # prefix must come back as a cache READ.
    history = [
        {"role": "user", "content": "what is the policy?"},
        {"role": "assistant", "content": first.content[0].text},
    ]
    second = client.messages.create(
        **_optimized_request("and the SLA?", history=history)
    )
    u2 = second.usage
    assert u2.cache_read_input_tokens > 0, "warm cache must produce reads"
    assert u2.cache_read_input_tokens >= u1.cache_creation_input_tokens, (
        "turn 2 must re-read at least everything turn 1 wrote "
        f"(read {u2.cache_read_input_tokens} vs wrote {u1.cache_creation_input_tokens})"
    )
    # Usage invariant: the three prompt buckets always sum to the total.
    assert u2.total_prompt_tokens == second.cache_debug["total_prompt_tokens"]


def test_mock_respects_minimum_cacheable_prefix() -> None:
    client = MockAnthropicClient()
    tiny = {
        "model": DEFAULT_MODEL,
        "max_tokens": 64,
        "system": [{"type": "text", "text": "short",
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        ]}],
    }
    response = client.messages.create(**tiny)
    assert response.usage.cache_creation_input_tokens == 0, (
        "sub-minimum breakpoints must be silently ignored, like the real API"
    )
    assert response.cache_debug["breakpoints_below_minimum"] == 2


def test_mock_ttl_expiry() -> None:
    clock = FakeClock()
    client = MockAnthropicClient(cache_ttl_seconds=300.0, clock=clock)
    request = _optimized_request("what is the policy?")

    client.messages.create(**request)
    clock.advance(200)  # still inside the 5-minute TTL
    warm = client.messages.create(**request)
    assert warm.usage.cache_read_input_tokens > 0

    clock.advance(301)  # a read refreshed the TTL at t+200; now blow past it
    cold = client.messages.create(**request)
    assert cold.usage.cache_read_input_tokens == 0, "expired entries must miss"
    assert cold.usage.cache_creation_input_tokens > 0, "and be re-written"


def test_mock_read_refreshes_ttl() -> None:
    clock = FakeClock()
    client = MockAnthropicClient(cache_ttl_seconds=300.0, clock=clock)
    request = _optimized_request("what is the policy?")

    client.messages.create(**request)
    for _ in range(4):
        clock.advance(250)  # each read lands inside the TTL and refreshes it
        keep_alive = client.messages.create(**request)
        assert keep_alive.usage.cache_read_input_tokens > 0, (
            "reads inside the TTL must refresh the entry (production behavior)"
        )


def test_mock_rejects_more_than_four_breakpoints() -> None:
    client = MockAnthropicClient()
    marker = {"type": "ephemeral"}
    blocks = [
        {"type": "text", "text": f"block {i}", "cache_control": dict(marker)}
        for i in range(5)
    ]
    try:
        client.messages.create(
            model=DEFAULT_MODEL,
            max_tokens=64,
            messages=[{"role": "user", "content": blocks}],
        )
    except TooManyBreakpointsError:
        return
    raise AssertionError("5 cache_control markers must raise, like the API")


def test_prefix_edit_busts_downstream_cache_only() -> None:
    """Editing the system prompt busts the static cache; editing nothing keeps it."""
    client = MockAnthropicClient()
    proxy = CacheMasterProxy(model=DEFAULT_MODEL)
    question = [{"role": "user", "content": "hello"}]

    payload_a, _ = proxy.optimize(messages=question, system=_big_text())
    client.messages.create(**payload_a)

    # Same request again: full read, no new writes.
    repeat = client.messages.create(**payload_a)
    assert repeat.usage.cache_read_input_tokens > 0
    assert repeat.usage.cache_creation_input_tokens == 0

    # Now "a developer edits the system prompt" — one byte early in the
    # prefix. Everything downstream must be re-written.
    payload_b, _ = proxy.optimize(messages=question, system=_big_text() + " v2")
    busted = client.messages.create(**payload_b)
    assert busted.usage.cache_read_input_tokens == 0
    assert busted.usage.cache_creation_input_tokens > 0


# ---------------------------------------------------------------------------
# Rolling window
# ---------------------------------------------------------------------------

def test_rolling_window_hysteresis() -> None:
    window = RollingHistoryWindow(max_messages=10, retain_messages=4)
    for i in range(5):
        window.add_user(f"question {i}")
        window.add_assistant(f"answer {i}")
    # 10 messages: at capacity but not over — nothing trimmed yet.
    assert len(window) == 10
    assert window.trim_events == 0

    window.add_user("question 5")  # 11th message triggers one batch trim
    assert window.trim_events == 1
    assert len(window) <= 4 + 1  # retain target (+1 if boundary advanced)
    assert window.messages[0]["role"] == "user", "window must start on a user turn"

    # The next several turns must NOT re-trim (hysteresis, not sliding).
    events_before = window.trim_events
    window.add_assistant("answer 5")
    window.add_user("question 6")
    window.add_assistant("answer 6")
    assert window.trim_events == events_before


def test_trim_busts_conversation_cache_but_not_static_cache() -> None:
    """The core Cache-Master guarantee: history trims never touch the
    system/knowledge-base cache, because it lives upstream of `messages`."""
    client = MockAnthropicClient()
    metrics = CacheMetrics(model=DEFAULT_MODEL)
    session = CacheAwareSession(
        client=client,
        model=DEFAULT_MODEL,
        system=_big_text(),
        max_messages=6,
        retain_messages=2,
        on_usage=metrics.record,
    )

    for i in range(6):  # enough turns to force at least one trim
        session.send(f"question number {i}?")

    assert session.window.trim_events >= 1, "the test must actually trim"

    # The turn right after a trim: the conversation prefix shifted, but the
    # static prefix (system + KB) must still be served from cache.
    response = session.send("post-trim question?")
    static_estimate = session.last_report.static_tokens_estimate
    read = response.usage.cache_read_input_tokens
    assert read >= static_estimate, (
        f"static prefix must survive the trim: read {read} < static {static_estimate}"
    )


# ---------------------------------------------------------------------------
# End-to-end: session + metrics
# ---------------------------------------------------------------------------

def test_end_to_end_session_roi() -> None:
    client = MockAnthropicClient()
    metrics = CacheMetrics(model=DEFAULT_MODEL)
    session = CacheAwareSession(
        client=client,
        model=DEFAULT_MODEL,
        system="You are a support analyst for the attached knowledge base.",
        static_documents=[{"title": "kb", "text": _big_text(2000)}],
        on_usage=metrics.record,
    )

    for i in range(5):
        session.send(f"scripted question {i}?")

    assert len(metrics.turns) == 5
    assert metrics.turns[0].cache_read_tokens == 0, "turn 1 is always cold"
    for turn in metrics.turns[1:]:
        assert turn.cache_read_tokens > 0, "turns 2+ must hit the cache"

    assert metrics.cache_hit_rate > 0.5, (
        f"a 5-turn KB conversation should be mostly cached, "
        f"got {metrics.cache_hit_rate:.1%}"
    )
    assert metrics.dollars_saved > 0, "5 turns must net positive savings"
    assert metrics.baseline_cost().total > metrics.actual_cost().total

    snapshot = metrics.to_dict()
    assert snapshot["requests"] == 5
    assert snapshot["cost"]["saved_usd"] > 0
    # The dashboard must render without raising, colors or not.
    assert "FINANCIAL ROI" in metrics.render_dashboard()


def test_pricing_math_exact() -> None:
    """Hand-checked ROI arithmetic on round numbers."""
    metrics = CacheMetrics(model="claude-3-5-sonnet-20241022")
    profile = get_model_profile("claude-3-5-sonnet-20241022")
    assert profile.input_per_mtok == 3.00
    assert profile.cache_write_per_mtok == 3.75
    assert profile.cache_read_per_mtok == 0.30

    metrics.record({
        "input_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
        "output_tokens": 0,
    })
    actual = metrics.actual_cost().total
    baseline = metrics.baseline_cost().total
    assert abs(actual - (3.00 + 3.75 + 0.30)) < 1e-9
    assert abs(baseline - 9.00) < 1e-9
    assert abs(metrics.dollars_saved - (9.00 - 7.05)) < 1e-9


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> int:
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"pass  {name}")
    print()
    print(f"{passed} passed, {failed} failed, {len(tests)} total")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
