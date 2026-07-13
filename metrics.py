"""
Cache-Master :: Metrics & ROI Analytics
========================================

Monitors API traffic (real or simulated) and answers the questions a
finance-conscious engineering team actually asks:

  * Cache Hit Rate      — what share of prompt tokens were served from cache?
  * Token breakdown     — uncached vs cache-write vs cache-read volumes.
  * Financial ROI       — dollars actually spent vs the counterfactual spend
                          with no caching at all, using real per-model
                          pricing (Claude 3.5 Sonnet: $3.00/MTok base input,
                          $3.75/MTok cache write, $0.30/MTok cache read).

Feed it ``usage`` objects from any Messages API response — the mock client's
``SimulatedUsage`` and the real SDK's ``Usage`` both work, since only the
four standard fields are read: ``input_tokens``, ``output_tokens``,
``cache_creation_input_tokens``, ``cache_read_input_tokens``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from cache_master_proxy import get_model_profile

# Colorama is optional: the dashboard degrades gracefully to plain text.
try:
    from colorama import Fore, Style, init as _colorama_init
    _colorama_init(autoreset=False)
    _HAS_COLOR = True
except ImportError:  # pragma: no cover - exercised only without colorama
    class _NoColor:
        def __getattr__(self, _name: str) -> str:
            return ""
    Fore = _NoColor()   # type: ignore[assignment]
    Style = _NoColor()  # type: ignore[assignment]
    _HAS_COLOR = False


def _fmt_usd(amount: float) -> str:
    """Format small dollar amounts with enough precision to be meaningful."""
    if amount == 0:
        return "$0.00"
    if abs(amount) < 0.01:
        return f"${amount:.6f}"
    if abs(amount) < 1:
        return f"${amount:.4f}"
    return f"${amount:,.2f}"


def _fmt_tokens(n: int) -> str:
    return f"{n:,}"


def _bar(fraction: float, width: int = 28, fill: str = "█", empty: str = "░") -> str:
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    return fill * filled + empty * (width - filled)


@dataclass
class TurnRecord:
    """One API call's worth of accounting."""
    label: str
    input_tokens: int
    cache_creation_tokens: int
    cache_read_tokens: int
    output_tokens: int

    @property
    def total_prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    @property
    def hit_rate(self) -> float:
        total = self.total_prompt_tokens
        return (self.cache_read_tokens / total) if total else 0.0


@dataclass
class CostBreakdown:
    uncached_cost: float
    cache_write_cost: float
    cache_read_cost: float
    output_cost: float

    @property
    def total(self) -> float:
        return (
            self.uncached_cost
            + self.cache_write_cost
            + self.cache_read_cost
            + self.output_cost
        )


class CacheMetrics:
    """Accumulates usage across requests and computes ROI vs no-cache."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.profile = get_model_profile(model)
        self.turns: list[TurnRecord] = []
        self._reports: list[Any] = []

    # -- recording ----------------------------------------------------------

    def record(self, usage: Any, report: Any = None, label: Optional[str] = None) -> TurnRecord:
        """Record one response's usage. ``usage`` may be the mock's
        SimulatedUsage, the real SDK's Usage object, or a plain dict."""
        def get(name: str) -> int:
            if isinstance(usage, dict):
                return int(usage.get(name) or 0)
            return int(getattr(usage, name, 0) or 0)

        turn = TurnRecord(
            label=label or f"request {len(self.turns) + 1}",
            input_tokens=get("input_tokens"),
            cache_creation_tokens=get("cache_creation_input_tokens"),
            cache_read_tokens=get("cache_read_input_tokens"),
            output_tokens=get("output_tokens"),
        )
        self.turns.append(turn)
        self._reports.append(report)
        return turn

    # -- token aggregates -----------------------------------------------------

    @property
    def total_uncached_tokens(self) -> int:
        return sum(t.input_tokens for t in self.turns)

    @property
    def total_cache_creation_tokens(self) -> int:
        return sum(t.cache_creation_tokens for t in self.turns)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(t.cache_read_tokens for t in self.turns)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(t.total_prompt_tokens for t in self.turns)

    @property
    def total_output_tokens(self) -> int:
        return sum(t.output_tokens for t in self.turns)

    @property
    def cache_hit_rate(self) -> float:
        """Token-weighted: share of all prompt tokens served from cache."""
        total = self.total_prompt_tokens
        return (self.total_cache_read_tokens / total) if total else 0.0

    @property
    def request_hit_rate(self) -> float:
        """Share of requests that read anything from cache."""
        if not self.turns:
            return 0.0
        hits = sum(1 for t in self.turns if t.cache_read_tokens > 0)
        return hits / len(self.turns)

    # -- cost math ------------------------------------------------------------

    def actual_cost(self) -> CostBreakdown:
        """What was actually billed, with Cache-Master's caching in effect."""
        p = self.profile
        return CostBreakdown(
            uncached_cost=self.total_uncached_tokens * p.input_per_mtok / 1_000_000,
            cache_write_cost=self.total_cache_creation_tokens * p.cache_write_per_mtok / 1_000_000,
            cache_read_cost=self.total_cache_read_tokens * p.cache_read_per_mtok / 1_000_000,
            output_cost=self.total_output_tokens * p.output_per_mtok / 1_000_000,
        )

    def baseline_cost(self) -> CostBreakdown:
        """Counterfactual: the same traffic with zero caching — every prompt
        token billed at the full base input rate."""
        p = self.profile
        return CostBreakdown(
            uncached_cost=self.total_prompt_tokens * p.input_per_mtok / 1_000_000,
            cache_write_cost=0.0,
            cache_read_cost=0.0,
            output_cost=self.total_output_tokens * p.output_per_mtok / 1_000_000,
        )

    @property
    def dollars_saved(self) -> float:
        return self.baseline_cost().total - self.actual_cost().total

    @property
    def input_cost_reduction_pct(self) -> float:
        """Savings as a share of the baseline *input* bill (the number the
        caching feature actually moves; output cost is unaffected)."""
        baseline_input = (
            self.baseline_cost().total - self.baseline_cost().output_cost
        )
        actual_input = self.actual_cost().total - self.actual_cost().output_cost
        if baseline_input <= 0:
            return 0.0
        return (baseline_input - actual_input) / baseline_input

    def to_dict(self) -> dict[str, Any]:
        actual, baseline = self.actual_cost(), self.baseline_cost()
        return {
            "model": self.model,
            "requests": len(self.turns),
            "tokens": {
                "prompt_total": self.total_prompt_tokens,
                "uncached": self.total_uncached_tokens,
                "cache_creation": self.total_cache_creation_tokens,
                "cache_read": self.total_cache_read_tokens,
                "output": self.total_output_tokens,
            },
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "request_hit_rate": round(self.request_hit_rate, 4),
            "cost": {
                "actual_usd": round(actual.total, 6),
                "baseline_no_cache_usd": round(baseline.total, 6),
                "saved_usd": round(self.dollars_saved, 6),
                "input_cost_reduction_pct": round(self.input_cost_reduction_pct * 100, 2),
            },
            "turns": [
                {
                    "label": t.label,
                    "input_tokens": t.input_tokens,
                    "cache_creation_input_tokens": t.cache_creation_tokens,
                    "cache_read_input_tokens": t.cache_read_tokens,
                    "output_tokens": t.output_tokens,
                    "hit_rate": round(t.hit_rate, 4),
                }
                for t in self.turns
            ],
        }

    # -- dashboard rendering ----------------------------------------------------

    def render_dashboard(self, width: int = 78) -> str:
        """A formatted terminal dashboard summarizing tokens and ROI."""
        p = self.profile
        actual, baseline = self.actual_cost(), self.baseline_cost()
        saved = self.dollars_saved
        hit = self.cache_hit_rate

        C_HEAD = Fore.CYAN + Style.BRIGHT
        C_OK = Fore.GREEN + Style.BRIGHT
        C_WARN = Fore.YELLOW
        C_DIM = Style.DIM
        C_RESET = Style.RESET_ALL

        inner = width - 2
        top = "╔" + "═" * inner + "╗"
        bottom = "╚" + "═" * inner + "╝"
        divider = "╠" + "═" * inner + "╣"

        def row(text: str = "", color: str = "") -> str:
            # Pad based on the *visible* length (color codes are zero-width).
            visible = len(text)
            pad = max(0, inner - 2 - visible)
            return "║ " + color + text + C_RESET + " " * pad + " ║"

        lines: list[str] = [top]
        lines.append(row("CACHE-MASTER  ::  PROMPT CACHING PERFORMANCE DASHBOARD", C_HEAD))
        lines.append(row(f"model: {self.model}   requests: {len(self.turns)}", C_DIM))
        lines.append(divider)

        # -- cache efficiency -------------------------------------------------
        lines.append(row("CACHE EFFICIENCY", C_HEAD))
        hit_color = C_OK if hit >= 0.5 else C_WARN
        lines.append(row(
            f"  Token hit rate    {_bar(hit)}  {hit * 100:5.1f}%", hit_color
        ))
        req_hit = self.request_hit_rate
        lines.append(row(
            f"  Request hit rate  {_bar(req_hit)}  {req_hit * 100:5.1f}%",
            C_OK if req_hit >= 0.5 else C_WARN,
        ))
        lines.append(divider)

        # -- token ledger -------------------------------------------------------
        lines.append(row("TOKEN LEDGER (prompt side)", C_HEAD))
        total = max(1, self.total_prompt_tokens)
        rows = [
            ("Cached reads   @ 0.1x", self.total_cache_read_tokens, C_OK),
            ("Cache writes   @ 1.25x", self.total_cache_creation_tokens, C_WARN),
            ("Uncached input @ 1.0x", self.total_uncached_tokens, ""),
        ]
        for name, tokens, color in rows:
            share = tokens / total
            lines.append(row(
                f"  {name:<23}{_fmt_tokens(tokens):>10} tok  {_bar(share, 16)} {share * 100:5.1f}%",
                color,
            ))
        lines.append(row(
            f"  {'Total prompt tokens':<23}{_fmt_tokens(self.total_prompt_tokens):>10} tok",
            C_DIM,
        ))
        lines.append(row(
            f"  {'Output tokens':<23}{_fmt_tokens(self.total_output_tokens):>10} tok",
            C_DIM,
        ))
        lines.append(divider)

        # -- financial ROI --------------------------------------------------------
        lines.append(row("FINANCIAL ROI", C_HEAD))
        lines.append(row(
            f"  Pricing: base ${p.input_per_mtok:.2f}/M | write ${p.cache_write_per_mtok:.2f}/M "
            f"| read ${p.cache_read_per_mtok:.2f}/M | out ${p.output_per_mtok:.2f}/M",
            C_DIM,
        ))
        lines.append(row(
            f"  Bill WITHOUT caching (baseline) : {_fmt_usd(baseline.total):>12}"
        ))
        lines.append(row(
            f"  Bill WITH Cache-Master (actual) : {_fmt_usd(actual.total):>12}"
        ))
        saved_color = C_OK if saved > 0 else C_WARN
        sign = "SAVED" if saved >= 0 else "PREMIUM PAID (write-heavy so far)"
        lines.append(row(
            f"  {sign:<32}: {_fmt_usd(abs(saved)):>12}", saved_color
        ))
        lines.append(row(
            f"  Input-cost reduction            : "
            f"{self.input_cost_reduction_pct * 100:11.1f}%",
            saved_color,
        ))
        lines.append(divider)

        # -- per-turn table ---------------------------------------------------------
        lines.append(row("PER-REQUEST BREAKDOWN", C_HEAD))
        lines.append(row(
            f"  {'label':<10}{'uncached':>10}{'written':>10}{'read':>10}"
            f"{'hit%':>8}{'saved':>12}",
            C_DIM,
        ))
        cumulative_saved = 0.0
        for t in self.turns:
            turn_baseline = t.total_prompt_tokens * p.input_per_mtok / 1_000_000
            turn_actual = (
                t.input_tokens * p.input_per_mtok
                + t.cache_creation_tokens * p.cache_write_per_mtok
                + t.cache_read_tokens * p.cache_read_per_mtok
            ) / 1_000_000
            turn_saved = turn_baseline - turn_actual
            cumulative_saved += turn_saved
            color = C_OK if t.cache_read_tokens > 0 else ""
            lines.append(row(
                f"  {t.label:<10}{_fmt_tokens(t.input_tokens):>10}"
                f"{_fmt_tokens(t.cache_creation_tokens):>10}"
                f"{_fmt_tokens(t.cache_read_tokens):>10}"
                f"{t.hit_rate * 100:>7.1f}%"
                f"{_fmt_usd(turn_saved):>12}",
                color,
            ))
        lines.append(row(
            f"  {'cumulative input-side savings':<48}{_fmt_usd(cumulative_saved):>12}",
            C_OK if cumulative_saved > 0 else C_WARN,
        ))
        lines.append(bottom)
        return "\n".join(lines)
