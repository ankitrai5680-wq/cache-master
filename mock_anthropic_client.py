"""
Cache-Master :: Mock Anthropic Client
======================================

A drop-in, fully offline stand-in for ``anthropic.Anthropic()`` that
faithfully simulates the server-side prompt-cache mechanics of the real
Messages API, so Cache-Master can be developed, demoed, and tested without
an API key or network access.

What it simulates (matching documented API behavior):

  * PREFIX HASHING — The prompt renders in the order tools -> system ->
    messages. Cache entries are keyed on the cumulative hash of every byte
    of the prefix up to each ``cache_control`` breakpoint. Change one byte
    early in the prefix and every downstream entry misses. The
    ``cache_control`` field itself is excluded from hashing (moving a
    marker does not invalidate content), exactly like the real API.

  * MINIMUM CACHEABLE PREFIX — Breakpoints whose prefix is below the
    model's minimum (1,024 tokens for Claude 3.5 Sonnet) are silently
    ignored: no error, no cache write. This is the trap Cache-Master's
    threshold logic exists to handle.

  * 4-BREAKPOINT LIMIT — More than 4 ``cache_control`` markers in one
    request raises the same class of error the API would return.

  * 5-MINUTE TTL WITH REFRESH-ON-READ — Entries expire after
    ``cache_ttl_seconds`` (default 300); every cache read refreshes the
    entry's TTL, like the production cache.

  * USAGE ACCOUNTING — Responses carry a ``usage`` object with the real
    field names: ``input_tokens`` (uncached remainder, full price),
    ``cache_creation_input_tokens`` (written this request, 1.25x price),
    ``cache_read_input_tokens`` (served from cache, 0.1x price), and
    ``output_tokens``. Their sum equals the total prompt size, matching
    the production invariant.

The interface mirrors the SDK: ``client.messages.create(model=...,
max_tokens=..., system=..., messages=..., tools=...)`` returns an object
with ``.id``, ``.role``, ``.content`` (a list of text blocks with
``.text``), ``.stop_reason``, ``.model`` and ``.usage``.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from cache_master_proxy import ClaudeTokenEstimator, get_model_profile


# ---------------------------------------------------------------------------
# Response objects (shaped like the SDK's)
# ---------------------------------------------------------------------------

@dataclass
class SimulatedUsage:
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_prompt_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
        }


@dataclass
class SimulatedTextBlock:
    text: str
    type: str = "text"


@dataclass
class SimulatedMessage:
    id: str
    model: str
    content: list[SimulatedTextBlock]
    usage: SimulatedUsage
    role: str = "assistant"
    type: str = "message"
    stop_reason: str = "end_turn"
    # Mock-only diagnostics (NOT part of the real API response) — used by the
    # demo dashboard and the test suite to introspect cache behavior.
    cache_debug: dict[str, Any] = field(default_factory=dict)


class TooManyBreakpointsError(ValueError):
    """Raised when a request carries more than 4 cache_control markers."""


# ---------------------------------------------------------------------------
# The simulated server-side cache
# ---------------------------------------------------------------------------

@dataclass
class _CacheEntry:
    prefix_tokens: int
    expires_at: float


class _SimulatedPromptCache:
    """Stores (model, cumulative-prefix-hash) -> entry, with TTL semantics."""

    def __init__(self, ttl_seconds: float, clock: Callable[[], float]) -> None:
        self.ttl_seconds = ttl_seconds
        self.clock = clock
        self._entries: dict[tuple[str, str], _CacheEntry] = {}

    def lookup(self, model: str, prefix_hash: str) -> Optional[_CacheEntry]:
        key = (model, prefix_hash)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at < self.clock():
            del self._entries[key]
            return None
        return entry

    def touch(self, model: str, prefix_hash: str) -> None:
        """Reads refresh the TTL, like the production cache."""
        key = (model, prefix_hash)
        if key in self._entries:
            self._entries[key].expires_at = self.clock() + self.ttl_seconds

    def store(self, model: str, prefix_hash: str, prefix_tokens: int) -> None:
        self._entries[(model, prefix_hash)] = _CacheEntry(
            prefix_tokens=prefix_tokens,
            expires_at=self.clock() + self.ttl_seconds,
        )

    def live_entry_count(self) -> int:
        now = self.clock()
        return sum(1 for e in self._entries.values() if e.expires_at >= now)


# ---------------------------------------------------------------------------
# The mock client
# ---------------------------------------------------------------------------

class _MessagesNamespace:
    """Mirrors ``client.messages`` on the real SDK."""

    def __init__(self, parent: "MockAnthropicClient") -> None:
        self._parent = parent

    def create(self, **kwargs: Any) -> SimulatedMessage:
        return self._parent._create_message(**kwargs)


class MockAnthropicClient:
    """Offline simulator for the Anthropic Messages API's caching behavior.

    Parameters
    ----------
    cache_ttl_seconds:
        Simulated cache lifetime. The production ephemeral cache is 300s.
    clock:
        Injectable time source (``time.monotonic`` by default) so tests can
        fast-forward past the TTL deterministically.
    response_generator:
        Optional ``fn(last_user_text) -> str`` to customize assistant
        replies. The default produces a deterministic canned answer.
    """

    MAX_BREAKPOINTS = 4

    def __init__(
        self,
        cache_ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        response_generator: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.estimator = ClaudeTokenEstimator()
        self.cache = _SimulatedPromptCache(cache_ttl_seconds, clock)
        self.response_generator = response_generator or self._default_response
        self.messages = _MessagesNamespace(self)
        self.request_count = 0
        self._id_counter = itertools.count(1)

    # -- request handling -----------------------------------------------

    def _create_message(
        self,
        model: str,
        max_tokens: int,
        messages: list[dict[str, Any]],
        system: Any = None,
        tools: Optional[list[dict[str, Any]]] = None,
        **_ignored: Any,
    ) -> SimulatedMessage:
        self.request_count += 1
        profile = get_model_profile(model)

        # Flatten the request into the API's rendered prefix order:
        # tools -> system -> messages. Each unit carries (hash-material,
        # token-estimate, has-breakpoint).
        units = self._flatten_prompt(system=system, messages=messages, tools=tools)

        breakpoint_count = sum(1 for _, _, has_bp in units if has_bp)
        if breakpoint_count > self.MAX_BREAKPOINTS:
            raise TooManyBreakpointsError(
                f"A maximum of {self.MAX_BREAKPOINTS} cache_control blocks are "
                f"allowed per request; got {breakpoint_count}."
            )

        # Cumulative hashing over the prefix.
        cumulative_hash = hashlib.sha256(b"cache-master-prefix-v1")
        cumulative_tokens = 0
        boundaries: list[tuple[str, int, bool]] = []  # (hash, tokens, has_bp)
        for material, tokens, has_bp in units:
            cumulative_hash.update(material.encode("utf-8"))
            cumulative_tokens += tokens
            boundaries.append((cumulative_hash.hexdigest(), cumulative_tokens, has_bp))
        total_prompt_tokens = cumulative_tokens

        # --- longest matching cached prefix (the cache READ) -------------
        read_tokens = 0
        read_hash: Optional[str] = None
        for prefix_hash, tokens, _ in boundaries:
            if self.cache.lookup(model, prefix_hash) is not None:
                read_tokens = tokens
                read_hash = prefix_hash
        if read_hash is not None:
            self.cache.touch(model, read_hash)

        # --- cache WRITES at this request's breakpoints -------------------
        # Every breakpoint whose prefix clears the model minimum creates or
        # refreshes an entry. Tokens beyond the read point, up to the
        # furthest *effective* breakpoint, are billed as cache creation.
        below_minimum = 0
        furthest_effective_bp_tokens = 0
        for prefix_hash, tokens, has_bp in boundaries:
            if not has_bp:
                continue
            if tokens < profile.min_cacheable_tokens:
                below_minimum += 1  # silently ignored, exactly like the API
                continue
            self.cache.store(model, prefix_hash, tokens)
            furthest_effective_bp_tokens = max(furthest_effective_bp_tokens, tokens)

        creation_tokens = max(0, furthest_effective_bp_tokens - read_tokens)
        uncached_tokens = total_prompt_tokens - read_tokens - creation_tokens

        # --- synthesize the assistant reply --------------------------------
        last_user_text = self._extract_last_user_text(messages)
        reply_text = self.response_generator(last_user_text)
        output_tokens = min(max_tokens, self.estimator.estimate_text(reply_text))

        usage = SimulatedUsage(
            input_tokens=uncached_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=creation_tokens,
            cache_read_input_tokens=read_tokens,
        )
        return SimulatedMessage(
            id=f"msg_mock_{next(self._id_counter):08d}",
            model=model,
            content=[SimulatedTextBlock(text=reply_text)],
            usage=usage,
            cache_debug={
                "total_prompt_tokens": total_prompt_tokens,
                "matched_prefix_tokens": read_tokens,
                "written_prefix_tokens": furthest_effective_bp_tokens,
                "breakpoints_seen": breakpoint_count,
                "breakpoints_below_minimum": below_minimum,
                "live_cache_entries": self.cache.live_entry_count(),
            },
        )

    # -- prompt flattening ------------------------------------------------

    def _flatten_prompt(
        self,
        system: Any,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
    ) -> list[tuple[str, int, bool]]:
        """Render the request into ordered (hash_material, tokens, has_bp)
        units, mirroring the API's tools -> system -> messages order."""
        units: list[tuple[str, int, bool]] = []

        for tool in tools or []:
            has_bp = "cache_control" in tool
            units.append((
                self._canonical(tool, kind="tool"),
                self.estimator.estimate_tool(tool),
                has_bp,
            ))

        for block in self._as_blocks(system):
            has_bp = "cache_control" in block
            units.append((
                self._canonical(block, kind="system"),
                self.estimator.estimate_block(block),
                has_bp,
            ))

        for message in messages or []:
            role = message.get("role", "user")
            content = message.get("content", "")
            blocks = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else content
            )
            for i, block in enumerate(blocks):
                has_bp = "cache_control" in block
                tokens = self.estimator.estimate_block(block)
                if i == 0:
                    tokens += self.estimator.MESSAGE_OVERHEAD_TOKENS
                units.append((
                    self._canonical(block, kind=f"message:{role}"),
                    tokens,
                    has_bp,
                ))
        return units

    @staticmethod
    def _as_blocks(system: Any) -> list[dict[str, Any]]:
        if system is None:
            return []
        if isinstance(system, str):
            return [{"type": "text", "text": system}] if system.strip() else []
        return list(system)

    @staticmethod
    def _canonical(obj: dict[str, Any], kind: str) -> str:
        """Canonical hash material for a block. ``cache_control`` is excluded:
        adding or moving a marker never changes the content identity."""
        payload = {k: v for k, v in obj.items() if k != "cache_control"}
        return kind + "\x1f" + json.dumps(payload, sort_keys=True, ensure_ascii=False)

    # -- reply synthesis ----------------------------------------------------

    @staticmethod
    def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
        for message in reversed(messages or []):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                return content
            texts = [b.get("text", "") for b in content if b.get("type") == "text"]
            return " ".join(t for t in texts if t)
        return ""

    @staticmethod
    def _default_response(last_user_text: str) -> str:
        topic = last_user_text.strip().rstrip("?.!") or "your question"
        if len(topic) > 90:
            topic = topic[:87] + "..."
        return (
            f"Here is what the knowledge base says about \"{topic}\": the relevant "
            "policy is covered in the operations manual. In summary, the platform "
            "handles this case automatically, and the recommended next step is to "
            "confirm the account tier before applying any manual override. Let me "
            "know if you'd like the escalation path or the exact SLA figures."
        )
