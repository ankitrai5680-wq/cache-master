"""
Cache-Master :: Core Optimization Engine
=========================================

A smart preprocessing middleware for the Anthropic Messages API that
restructures request payloads to maximize prompt-cache hits.

The engine enforces the three invariants that Anthropic prompt caching
depends on:

  1. PREFIX ORDERING  — The API renders `tools` -> `system` -> `messages`.
     Static content (system persona, knowledge bases, tool definitions)
     must physically precede volatile content (rolling chat history,
     the user's newest question). Any byte change early in the prefix
     invalidates every cache breakpoint after it.

  2. MINIMUM CACHEABLE PREFIX — A `cache_control` breakpoint whose prefix
     is below the model's minimum (1,024 tokens for Claude 3.5 Sonnet)
     is silently ignored by the API: no error, just
     `cache_creation_input_tokens: 0`. Cache-Master estimates tokens and
     only attaches markers where they can actually take effect.

  3. BREAKPOINT BUDGET — The API allows at most 4 `cache_control`
     breakpoints per request. Cache-Master spends them at the optimal
     structural boundaries: [tools] | [system + knowledge base] |
     [conversation history].

It also guards against the classic cache-buster: a rolling history window
that shifts the front of the conversation every turn. The
`RollingHistoryWindow` trims in batches (hysteresis) so the prefix stays
byte-stable for many turns at a time, and trimming can never touch the
system/tools prefix, whose breakpoints live upstream of `messages`.

Token counting note
-------------------
This module ships a deterministic heuristic estimator
(`ClaudeTokenEstimator`) calibrated for Claude-family tokenizers, so the
project runs fully offline. It deliberately over-estimates by a small
margin: over-estimating can only cause a harmless no-op marker on a
too-short prefix, while under-estimating would skip caching that was
actually possible. In production, swap in the authoritative
`client.messages.count_tokens(...)` endpoint (see README).
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Model registry: minimum cacheable prefix + pricing (USD per million tokens)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelProfile:
    """Cache behavior + pricing for one Claude model."""
    model_id: str
    min_cacheable_tokens: int      # prefixes below this are silently not cached
    input_per_mtok: float          # base (uncached) input price
    cache_write_per_mtok: float    # 5-minute-TTL cache write (1.25x base)
    cache_read_per_mtok: float     # cache read (0.1x base)
    output_per_mtok: float


MODEL_REGISTRY: dict[str, ModelProfile] = {
    # The reference model for this project's ROI math, per the product spec:
    # $3.00/MTok base input vs $0.30/MTok cache read (90% discount),
    # $3.75/MTok cache write premium, 1,024-token minimum cacheable prefix.
    "claude-3-5-sonnet-20241022": ModelProfile(
        model_id="claude-3-5-sonnet-20241022",
        min_cacheable_tokens=1024,
        input_per_mtok=3.00,
        cache_write_per_mtok=3.75,
        cache_read_per_mtok=0.30,
        output_per_mtok=15.00,
    ),
    "claude-sonnet-4-5": ModelProfile(
        model_id="claude-sonnet-4-5",
        min_cacheable_tokens=1024,
        input_per_mtok=3.00,
        cache_write_per_mtok=3.75,
        cache_read_per_mtok=0.30,
        output_per_mtok=15.00,
    ),
    "claude-sonnet-4-6": ModelProfile(
        model_id="claude-sonnet-4-6",
        min_cacheable_tokens=2048,
        input_per_mtok=3.00,
        cache_write_per_mtok=3.75,
        cache_read_per_mtok=0.30,
        output_per_mtok=15.00,
    ),
    "claude-opus-4-8": ModelProfile(
        model_id="claude-opus-4-8",
        min_cacheable_tokens=4096,
        input_per_mtok=5.00,
        cache_write_per_mtok=6.25,
        cache_read_per_mtok=0.50,
        output_per_mtok=25.00,
    ),
    "claude-haiku-4-5": ModelProfile(
        model_id="claude-haiku-4-5",
        min_cacheable_tokens=4096,
        input_per_mtok=1.00,
        cache_write_per_mtok=1.25,
        cache_read_per_mtok=0.10,
        output_per_mtok=5.00,
    ),
}

DEFAULT_MODEL = "claude-3-5-sonnet-20241022"


def get_model_profile(model_id: str) -> ModelProfile:
    """Look up a model profile; unknown models fall back to the default's
    conservative economics so the middleware never crashes on a new ID."""
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    fallback = MODEL_REGISTRY[DEFAULT_MODEL]
    return ModelProfile(
        model_id=model_id,
        min_cacheable_tokens=fallback.min_cacheable_tokens,
        input_per_mtok=fallback.input_per_mtok,
        cache_write_per_mtok=fallback.cache_write_per_mtok,
        cache_read_per_mtok=fallback.cache_read_per_mtok,
        output_per_mtok=fallback.output_per_mtok,
    )


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

class ClaudeTokenEstimator:
    """Deterministic, offline token estimator calibrated for Claude models.

    English prose averages ~3.5-4.0 characters per token on Claude-family
    tokenizers; code and dense punctuation run heavier. We blend a
    character-based and a word-based estimate and bias ~5-8% high, which is
    the safe direction for cache-threshold decisions (see module docstring).
    """

    # Structural overhead the API adds around content on the wire.
    BLOCK_OVERHEAD_TOKENS = 6
    MESSAGE_OVERHEAD_TOKENS = 4
    TOOL_OVERHEAD_TOKENS = 12

    _WORD_RE = re.compile(r"\S+")

    def estimate_text(self, text: str) -> int:
        if not text:
            return 0
        chars = len(text)
        words = len(self._WORD_RE.findall(text))
        char_based = chars / 3.7
        word_based = words * 1.35
        return max(1, int(round(0.5 * char_based + 0.5 * word_based)))

    def estimate_block(self, block: dict[str, Any]) -> int:
        """Estimate one content block (text / image / tool_result / ...)."""
        block_type = block.get("type", "text")
        if block_type == "text":
            body = self.estimate_text(block.get("text", ""))
        elif block_type == "image":
            body = 1200  # rough flat cost for a mid-size image
        else:
            # tool_use / tool_result / document / anything else:
            # estimate from the canonical JSON of the block payload.
            payload = {k: v for k, v in block.items() if k != "cache_control"}
            body = self.estimate_text(json.dumps(payload, sort_keys=True))
        return body + self.BLOCK_OVERHEAD_TOKENS

    def estimate_message(self, message: dict[str, Any]) -> int:
        content = message.get("content", "")
        if isinstance(content, str):
            body = self.estimate_text(content) + self.BLOCK_OVERHEAD_TOKENS
        else:
            body = sum(self.estimate_block(b) for b in content)
        return body + self.MESSAGE_OVERHEAD_TOKENS

    def estimate_tool(self, tool: dict[str, Any]) -> int:
        payload = {k: v for k, v in tool.items() if k != "cache_control"}
        return (
            self.estimate_text(json.dumps(payload, sort_keys=True))
            + self.TOOL_OVERHEAD_TOKENS
        )


# ---------------------------------------------------------------------------
# Optimization report — what the proxy did and why
# ---------------------------------------------------------------------------

@dataclass
class Breakpoint:
    """A cache_control marker the proxy attached, with its rationale."""
    location: str            # "tools" | "system" | "conversation" | "conversation-intermediate"
    cumulative_tokens: int   # estimated prefix size at this boundary
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "location": self.location,
            "cumulative_tokens": self.cumulative_tokens,
            "description": self.description,
        }


@dataclass
class OptimizationReport:
    """Structured explanation of one optimize() pass."""
    model: str
    min_cacheable_tokens: int
    static_tokens_estimate: int = 0      # tools + system + knowledge docs
    dynamic_tokens_estimate: int = 0     # conversation history
    breakpoints: list[Breakpoint] = field(default_factory=list)
    stripped_markers: int = 0            # misplaced cache_control we removed
    warnings: list[str] = field(default_factory=list)
    layout: list[str] = field(default_factory=list)

    @property
    def total_tokens_estimate(self) -> int:
        return self.static_tokens_estimate + self.dynamic_tokens_estimate

    @property
    def static_cached(self) -> bool:
        return any(bp.location in ("tools", "system") for bp in self.breakpoints)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "min_cacheable_tokens": self.min_cacheable_tokens,
            "static_tokens_estimate": self.static_tokens_estimate,
            "dynamic_tokens_estimate": self.dynamic_tokens_estimate,
            "total_tokens_estimate": self.total_tokens_estimate,
            "static_cached": self.static_cached,
            "breakpoints": [bp.to_dict() for bp in self.breakpoints],
            "stripped_markers": self.stripped_markers,
            "warnings": self.warnings,
            "layout": self.layout,
        }


# ---------------------------------------------------------------------------
# The proxy
# ---------------------------------------------------------------------------

class CacheMasterProxy:
    """Restructures Messages API payloads for maximum prompt-cache reuse.

    Usage::

        proxy = CacheMasterProxy(model="claude-3-5-sonnet-20241022")
        payload, report = proxy.optimize(
            system="You are a support agent...",
            static_documents=[{"title": "KB", "text": big_knowledge_base}],
            messages=history_window.messages,
            tools=[...],
        )
        response = client.messages.create(**payload)
    """

    MAX_BREAKPOINTS = 4
    # If a single request appends more than ~20 content blocks past the last
    # cached boundary, the API's breakpoint lookback window can miss the
    # previous cache entry. We drop an intermediate marker to stay inside it.
    LOOKBACK_BLOCK_LIMIT = 20
    INTERMEDIATE_MARKER_OFFSET = 15

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        token_estimator: Optional[ClaudeTokenEstimator] = None,
        conversation_caching: bool = True,
        cache_ttl: str = "5m",
    ) -> None:
        self.model = model
        self.profile = get_model_profile(model)
        self.estimator = token_estimator or ClaudeTokenEstimator()
        self.conversation_caching = conversation_caching
        if cache_ttl not in ("5m", "1h"):
            raise ValueError("cache_ttl must be '5m' or '1h'")
        self.cache_ttl = cache_ttl

    # -- public API ---------------------------------------------------------

    def optimize(
        self,
        messages: list[dict[str, Any]],
        system: Any = None,
        tools: Optional[list[dict[str, Any]]] = None,
        static_documents: Optional[list[Any]] = None,
        max_tokens: int = 1024,
        **passthrough: Any,
    ) -> tuple[dict[str, Any], OptimizationReport]:
        """Build a cache-optimized Messages API payload.

        Returns ``(payload, report)`` where ``payload`` is ready to splat
        into ``client.messages.create(**payload)`` and ``report`` explains
        every decision the middleware made.
        """
        report = OptimizationReport(
            model=self.model,
            min_cacheable_tokens=self.profile.min_cacheable_tokens,
        )

        norm_tools = self._normalize_tools(tools, report)
        norm_system = self._normalize_system(system, static_documents, report)
        norm_messages = self._normalize_messages(messages, report)

        # --- token accounting over the rendered prefix order ---------------
        tools_tokens = sum(self.estimator.estimate_tool(t) for t in norm_tools)
        system_tokens = sum(self.estimator.estimate_block(b) for b in norm_system)
        message_tokens = sum(self.estimator.estimate_message(m) for m in norm_messages)

        report.static_tokens_estimate = tools_tokens + system_tokens
        report.dynamic_tokens_estimate = message_tokens

        # --- breakpoint placement ------------------------------------------
        budget = self.MAX_BREAKPOINTS
        cumulative = 0
        marker = self._cache_control()

        # 1) Tools boundary. Only worth a dedicated marker when the tool set
        #    alone clears the minimum — otherwise the system marker (which
        #    caches tools + system together) covers it for free.
        cumulative += tools_tokens
        if norm_tools and budget > 0 and tools_tokens >= self.profile.min_cacheable_tokens:
            norm_tools[-1]["cache_control"] = marker.copy()
            report.breakpoints.append(Breakpoint(
                location="tools",
                cumulative_tokens=cumulative,
                description=(
                    f"Tool definitions alone are ~{tools_tokens} tokens "
                    f"(>= {self.profile.min_cacheable_tokens} minimum); pinned "
                    "so a later system-prompt edit cannot bust the tool cache."
                ),
            ))
            budget -= 1

        # 2) System boundary — the workhorse marker. Caches tools + system
        #    persona + knowledge documents in one entry.
        cumulative += system_tokens
        if norm_system and budget > 0:
            if cumulative >= self.profile.min_cacheable_tokens:
                norm_system[-1]["cache_control"] = marker.copy()
                report.breakpoints.append(Breakpoint(
                    location="system",
                    cumulative_tokens=cumulative,
                    description=(
                        f"Static prefix (tools + system + documents) is "
                        f"~{cumulative} tokens; cached as one entry. Rolling "
                        "history changes downstream can never invalidate it."
                    ),
                ))
                budget -= 1
            else:
                report.warnings.append(
                    f"Static prefix is only ~{cumulative} estimated tokens, below the "
                    f"{self.profile.min_cacheable_tokens}-token minimum for "
                    f"{self.model}. The API would silently ignore a cache_control "
                    "marker here, so none was attached. Add more static context "
                    "(knowledge documents, richer system prompt) to unlock caching."
                )

        # 3) Conversation boundary — incremental multi-turn caching. The
        #    marker rides the last content block of the newest message; next
        #    turn, this entire prefix is a cache read.
        conversation_blocks = sum(
            len(m["content"]) for m in norm_messages
        )
        if self.conversation_caching and norm_messages and budget > 0:
            total_with_history = cumulative + message_tokens
            if total_with_history >= self.profile.min_cacheable_tokens:
                # Intermediate marker if this request's message tail is longer
                # than the API's breakpoint lookback window.
                if conversation_blocks > self.LOOKBACK_BLOCK_LIMIT and budget > 1:
                    placed = self._place_intermediate_marker(
                        norm_messages, marker, cumulative, report
                    )
                    if placed:
                        budget -= 1

                last_blocks = norm_messages[-1]["content"]
                last_blocks[-1]["cache_control"] = marker.copy()
                report.breakpoints.append(Breakpoint(
                    location="conversation",
                    cumulative_tokens=total_with_history,
                    description=(
                        "Marker on the final content block: this turn writes the "
                        "full conversation prefix to cache, so the next turn "
                        "reads every prior token at the ~90% discount."
                    ),
                ))
                budget -= 1
            elif not report.breakpoints:
                report.warnings.append(
                    "Entire request is below the minimum cacheable prefix; "
                    "no cache_control markers attached (they would be no-ops)."
                )

        # --- assemble payload ----------------------------------------------
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": norm_messages,
        }
        if norm_system:
            payload["system"] = norm_system
        if norm_tools:
            payload["tools"] = norm_tools
        payload.update(passthrough)

        report.layout = self._render_layout(norm_tools, norm_system, norm_messages, report)
        return payload, report

    # -- normalization helpers ----------------------------------------------

    def _cache_control(self) -> dict[str, str]:
        if self.cache_ttl == "1h":
            return {"type": "ephemeral", "ttl": "1h"}
        return {"type": "ephemeral"}

    def _strip_marker(self, block: dict[str, Any], report: OptimizationReport) -> dict[str, Any]:
        """Remove any pre-existing cache_control so we control placement.

        Developer-sprinkled markers in mid-history positions waste the
        4-breakpoint budget and often sit on volatile content where they
        thrash the cache. We strip them all and re-place deliberately.
        """
        if "cache_control" in block:
            block = {k: v for k, v in block.items() if k != "cache_control"}
            report.stripped_markers += 1
        return block

    def _normalize_tools(
        self, tools: Optional[list[dict[str, Any]]], report: OptimizationReport
    ) -> list[dict[str, Any]]:
        if not tools:
            return []
        normalized = []
        for tool in tools:
            normalized.append(self._strip_marker(copy.deepcopy(tool), report))
        # Deterministic ordering: a shuffled tool list is a classic silent
        # cache invalidator because tools render at position 0.
        normalized.sort(key=lambda t: t.get("name", ""))
        return normalized

    def _normalize_system(
        self,
        system: Any,
        static_documents: Optional[list[Any]],
        report: OptimizationReport,
    ) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []

        if isinstance(system, str) and system.strip():
            blocks.append({"type": "text", "text": system})
        elif isinstance(system, list):
            for item in system:
                if isinstance(item, str):
                    blocks.append({"type": "text", "text": item})
                elif isinstance(item, dict):
                    blocks.append(self._strip_marker(copy.deepcopy(item), report))

        for doc in static_documents or []:
            if isinstance(doc, str):
                title, text = "reference-document", doc
            elif isinstance(doc, dict):
                title = doc.get("title", "reference-document")
                text = doc.get("text", "")
            else:
                continue
            if not text.strip():
                continue
            blocks.append({
                "type": "text",
                "text": f'<document title="{title}">\n{text}\n</document>',
            })

        return blocks

    def _normalize_messages(
        self, messages: list[dict[str, Any]], report: OptimizationReport
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            msg = copy.deepcopy(message)
            content = msg.get("content", "")
            if isinstance(content, str):
                blocks = [{"type": "text", "text": content}]
            else:
                blocks = [self._strip_marker(b, report) for b in content]
            normalized.append({"role": msg.get("role", "user"), "content": blocks})
        return normalized

    def _place_intermediate_marker(
        self,
        norm_messages: list[dict[str, Any]],
        marker: dict[str, str],
        prefix_tokens: int,
        report: OptimizationReport,
    ) -> bool:
        """Drop a marker ~15 blocks before the end of the conversation so the
        final breakpoint's lookback window can always find a cache entry."""
        flat: list[tuple[int, int]] = []  # (message_idx, block_idx)
        for mi, message in enumerate(norm_messages):
            for bi in range(len(message["content"])):
                flat.append((mi, bi))
        target = len(flat) - self.INTERMEDIATE_MARKER_OFFSET
        if target <= 0:
            return False
        mi, bi = flat[target]
        norm_messages[mi]["content"][bi]["cache_control"] = marker.copy()

        tokens_at_target = prefix_tokens
        for m in norm_messages[:mi]:
            tokens_at_target += self.estimator.estimate_message(m)
        tokens_at_target += sum(
            self.estimator.estimate_block(b)
            for b in norm_messages[mi]["content"][: bi + 1]
        )
        report.breakpoints.append(Breakpoint(
            location="conversation-intermediate",
            cumulative_tokens=tokens_at_target,
            description=(
                "Long message tail (> 20 blocks): intermediate marker keeps the "
                "final breakpoint inside the API's cache lookback window."
            ),
        ))
        return True

    def _render_layout(
        self,
        tools: list[dict[str, Any]],
        system: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        report: OptimizationReport,
    ) -> list[str]:
        """Human-readable diagram of the rendered payload for dashboards."""
        cached_locations = {bp.location for bp in report.breakpoints}
        lines = []
        if tools:
            star = " *CACHED*" if "tools" in cached_locations or "system" in cached_locations else ""
            lines.append(f"[1. TOOLS       ] {len(tools)} definition(s){star}")
        if system:
            star = " *CACHED*" if "system" in cached_locations else ""
            lines.append(
                f"[2. SYSTEM      ] {len(system)} static block(s), "
                f"~{report.static_tokens_estimate} tok{star}"
            )
        star = " *CACHED*" if "conversation" in cached_locations else ""
        lines.append(
            f"[3. CONVERSATION] {len(messages)} message(s), "
            f"~{report.dynamic_tokens_estimate} tok{star}"
        )
        return lines


# ---------------------------------------------------------------------------
# Rolling history window
# ---------------------------------------------------------------------------

class RollingHistoryWindow:
    """A conversation buffer that trims with hysteresis.

    A naive rolling window ("keep the last N messages") pops one message off
    the front every turn once full — which shifts the conversation prefix
    every single turn and permanently busts the conversation cache. This
    window instead trims in *batches*: nothing moves until ``max_messages``
    is exceeded, then it cuts down to ``retain_messages`` in one stroke. The
    prefix stays byte-stable for ``max_messages - retain_messages`` turns
    between trims, and the system/tools cache (which lives upstream of
    ``messages``) is never affected at all.

    Trims always land on a ``user`` message so the conversation still starts
    with a user turn, as the API requires.
    """

    def __init__(self, max_messages: int = 40, retain_messages: int = 24) -> None:
        if retain_messages >= max_messages:
            raise ValueError("retain_messages must be smaller than max_messages")
        if retain_messages < 2:
            raise ValueError("retain_messages must be at least 2")
        self.max_messages = max_messages
        self.retain_messages = retain_messages
        self._messages: list[dict[str, Any]] = []
        self.trim_events = 0
        self.trimmed_messages_total = 0

    def add_user(self, content: Any) -> None:
        self._append({"role": "user", "content": content})

    def add_assistant(self, content: Any) -> None:
        self._append({"role": "assistant", "content": content})

    def _append(self, message: dict[str, Any]) -> None:
        self._messages.append(message)
        if len(self._messages) > self.max_messages:
            self._trim()

    def _trim(self) -> None:
        cut = len(self._messages) - self.retain_messages
        # Advance the cut point until it lands on a user message (the API
        # requires the first message to be role=user).
        while cut < len(self._messages) - 1 and self._messages[cut]["role"] != "user":
            cut += 1
        if cut <= 0:
            return
        self.trimmed_messages_total += cut
        self._messages = self._messages[cut:]
        self.trim_events += 1

    @property
    def messages(self) -> list[dict[str, Any]]:
        """A defensive copy of the current window."""
        return copy.deepcopy(self._messages)

    def __len__(self) -> int:
        return len(self._messages)


# ---------------------------------------------------------------------------
# Session convenience wrapper
# ---------------------------------------------------------------------------

class CacheAwareSession:
    """Glues a client + proxy + rolling window into a one-call chat session.

    ``client`` can be the offline ``MockAnthropicClient`` or a real
    ``anthropic.Anthropic()`` instance — both expose ``.messages.create``.
    ``on_usage`` (if given) is called after every turn with
    ``(usage, report, turn_label)`` — wire it to ``CacheMetrics.record``.
    """

    def __init__(
        self,
        client: Any,
        model: str = DEFAULT_MODEL,
        system: Any = None,
        static_documents: Optional[list[Any]] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        max_messages: int = 40,
        retain_messages: int = 24,
        on_usage: Optional[Callable[..., None]] = None,
    ) -> None:
        self.client = client
        self.proxy = CacheMasterProxy(model=model)
        self.window = RollingHistoryWindow(
            max_messages=max_messages, retain_messages=retain_messages
        )
        self.system = system
        self.static_documents = list(static_documents or [])
        self.tools = tools
        self.on_usage = on_usage
        self.turn_count = 0
        self.last_report: Optional[OptimizationReport] = None

    def add_document(self, title: str, text: str) -> None:
        """Register another static knowledge document.

        Note: this changes the static prefix, so the *next* request pays one
        cache re-write — after which the enlarged prefix is cached again.
        """
        self.static_documents.append({"title": title, "text": text})

    def send(self, user_text: str, max_tokens: int = 1024) -> Any:
        self.turn_count += 1
        self.window.add_user(user_text)

        payload, report = self.proxy.optimize(
            messages=self.window.messages,
            system=self.system,
            static_documents=self.static_documents,
            tools=self.tools,
            max_tokens=max_tokens,
        )
        self.last_report = report

        response = self.client.messages.create(**payload)

        assistant_text = "".join(
            getattr(block, "text", "") if not isinstance(block, dict) else block.get("text", "")
            for block in response.content
        )
        self.window.add_assistant(assistant_text)

        if self.on_usage is not None:
            self.on_usage(response.usage, report, f"turn {self.turn_count}")
        return response
