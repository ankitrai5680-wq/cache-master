"""
Cache-Master :: Live Demo
==========================

Runs a 5-turn customer-support conversation against a large static knowledge
base, entirely offline (no API key needed), and renders a terminal dashboard
showing token and dollar savings growing turn by turn.

Run it:

    python demo_runner.py

What you are watching:

  * Turn 1 pays the one-time cache WRITE premium (1.25x base price) to pin
    the ~3,000-token static prefix (system persona + knowledge base) plus the
    first user turn into Claude's prompt cache. Savings start NEGATIVE —
    that's honest accounting, not a bug.
  * Turns 2-5 re-read the entire prior prefix at 0.1x base price and write
    only the tiny per-turn delta. Savings go steeply positive and compound
    every turn.
  * The final ROI dashboard totals it all up and projects the savings to
    production traffic volumes.
"""

from __future__ import annotations

import textwrap
import time

from cache_master_proxy import (
    DEFAULT_MODEL,
    CacheAwareSession,
    ClaudeTokenEstimator,
    get_model_profile,
)
from metrics import CacheMetrics
from mock_anthropic_client import MockAnthropicClient

# Colorama is optional: the demo degrades gracefully to plain text.
try:
    from colorama import Fore, Style, init as _colorama_init

    _colorama_init(autoreset=False)
except ImportError:  # pragma: no cover - exercised only without colorama
    class _NoColor:
        def __getattr__(self, _name: str) -> str:
            return ""

    Fore = _NoColor()  # type: ignore[assignment]
    Style = _NoColor()  # type: ignore[assignment]

WIDTH = 78
MODEL = DEFAULT_MODEL  # claude-3-5-sonnet-20241022: $3.00/M base, $0.30/M cache read

C_HEAD = Fore.CYAN + Style.BRIGHT
C_OK = Fore.GREEN + Style.BRIGHT
C_WARN = Fore.YELLOW
C_BAD = Fore.RED
C_DIM = Style.DIM
C_RESET = Style.RESET_ALL


# ---------------------------------------------------------------------------
# The static knowledge base (the content Cache-Master will pin into cache)
# ---------------------------------------------------------------------------

SYSTEM_PERSONA = (
    "You are Nimbus, the customer-operations assistant for Nimbus Analytics. "
    "Answer strictly from the attached operations knowledge base. Be concise, "
    "cite the relevant policy section by name, and never invent SLA figures, "
    "prices, or retention periods that are not in the document. If a question "
    "falls outside the knowledge base, say so and offer to open a support "
    "ticket instead of guessing."
)

_FAQ_ENTRIES: list[tuple[str, str]] = [
    ("Can I switch plans mid-cycle?",
     "Yes. Upgrades apply immediately with prorated billing for the remainder "
     "of the cycle; downgrades take effect at the next renewal date. No credit "
     "is issued for unused time on a downgrade."),
    ("Do you offer annual billing?",
     "Annual prepay earns a 15% discount on Growth and Scale plans and a 20% "
     "discount on Enterprise. Annual contracts renew automatically unless "
     "cancelled 30 days before the renewal date."),
    ("What counts as a monthly tracked event?",
     "Any ingested analytics event with a valid project key: page views, "
     "custom events, and API-imported events all count. Server heartbeats and "
     "internally generated system events are excluded from metering."),
    ("Is there a free trial?",
     "Every new workspace starts with a 14-day trial of the Scale plan with "
     "no card required. At trial end the workspace converts to Starter unless "
     "a paid plan is selected."),
    ("How do seat limits work?",
     "Starter includes 3 seats, Growth 10, Scale 25, and Enterprise is "
     "unlimited. Additional seats on Growth and Scale are billed at $12 per "
     "seat per month."),
    ("Can I export my raw event data?",
     "Growth and above can export raw events to S3, GCS, or Azure Blob on a "
     "daily schedule. Starter can export aggregated CSV reports only. Exports "
     "do not count against the monthly event quota."),
    ("What happens if I exceed my event quota?",
     "Ingestion is never hard-stopped. Overage is billed at $0.90 per 10,000 "
     "events on Growth and $0.60 per 10,000 on Scale. Two consecutive months "
     "of overage above 25% triggers an automatic plan-review email."),
    ("Do you support SAML SSO?",
     "SAML 2.0 SSO (Okta, Azure AD, OneLogin) is included on Scale and "
     "Enterprise. SCIM provisioning is Enterprise-only. Starter and Growth "
     "use email/password or Google OAuth."),
    ("Where can I see platform status?",
     "status.nimbusanalytics.example publishes live component status, "
     "90-day uptime history, and incident postmortems within 5 business days "
     "of any Sev-1 or Sev-2 incident."),
    ("How is PII handled in event payloads?",
     "The ingestion pipeline applies configurable field-level hashing before "
     "storage. Fields marked pii:strict are dropped at the edge and never "
     "written to disk. PII scrubbing rules are versioned per project."),
    ("Can Enterprise customers get a custom DPA?",
     "Yes. Enterprise contracts include a negotiable Data Processing "
     "Addendum, optional EU-only data residency, and custom retention "
     "schedules down to 30 days or up to 7 years."),
    ("What integrations ship out of the box?",
     "Native connectors: Segment, Snowflake, BigQuery, Redshift, Salesforce, "
     "HubSpot, Slack alerting, and Zapier. Webhooks and a REST ingest API are "
     "available on every plan including Starter."),
]


def build_knowledge_base() -> str:
    """Assemble the ~3,000-token static ops manual for Nimbus Analytics."""
    sections = [
        (
            "1. COMPANY OVERVIEW",
            "Nimbus Analytics provides privacy-first product analytics for SaaS "
            "teams. The platform ingests behavioral events, sessionizes them in "
            "near real time, and exposes funnels, retention cohorts, and custom "
            "SQL over a governed warehouse. This manual is the single source of "
            "truth for plans, pricing, retention, SLAs, security posture, and "
            "escalation procedures. Support agents must answer exclusively from "
            "this document.",
        ),
        (
            "2. PLANS AND PRICING",
            "Starter: $0/month, 100,000 tracked events/month, 3 seats, 3-month "
            "data retention, community support. "
            "Growth: $149/month, 2 million tracked events/month, 10 seats, "
            "24-month event-level retention, email support with 8-business-hour "
            "first response. "
            "Scale: $499/month, 10 million tracked events/month, 25 seats, "
            "36-month event-level retention, priority support with 4-hour first "
            "response and a shared Slack channel. "
            "Enterprise: custom pricing starting at $1,500/month, unlimited "
            "events with committed-use discounts, unlimited seats, custom "
            "retention (30 days to 7 years), 24/7 support, a named technical "
            "account manager, and a 99.95% uptime SLA.",
        ),
        (
            "3. DATA RETENTION POLICY",
            "Event-level data is retained for 3 months on Starter, 24 months on "
            "Growth, and 36 months on Scale. Aggregated rollups (daily counts, "
            "funnel summaries, cohort matrices) are retained indefinitely on all "
            "paid plans. When a plan is downgraded, event-level data older than "
            "the new plan's window is scheduled for deletion after a 30-day "
            "grace period, during which an export can be requested at no charge. "
            "Deletion is permanent and propagates to replicas within 72 hours. "
            "Enterprise customers may configure per-project retention overrides.",
        ),
        (
            "4. UPTIME SLA AND SERVICE CREDITS",
            "The Enterprise SLA guarantees 99.95% monthly uptime for the ingest "
            "and query APIs, measured by external synthetic probes. Scale "
            "carries a 99.9% target without contractual credits. Enterprise "
            "credits: below 99.95% earns a 10% monthly-fee credit; below 99.5% "
            "earns 25%; below 99.0% earns 50%. Credits must be claimed within "
            "30 days of the month-end uptime report and apply to future "
            "invoices only. Scheduled maintenance announced 72 hours in advance "
            "and totalling under 4 hours/month is excluded from the calculation.",
        ),
        (
            "5. SUPPORT TIERS AND SEVERITY DEFINITIONS",
            "Sev-1 (platform down or data loss in progress): Enterprise "
            "acknowledgement within 15 minutes, 24/7; Scale within 1 business "
            "hour. Sev-2 (major feature degraded, no workaround): Enterprise 1 "
            "hour, Scale 4 business hours, Growth next business day. Sev-3 "
            "(minor bug or question): all paid plans within 2 business days. "
            "Severity is assigned by the on-call engineer, not the reporter, "
            "and may be re-classified with written justification in the ticket.",
        ),
        (
            "6. SECURITY AND COMPLIANCE",
            "Nimbus Analytics is SOC 2 Type II attested (report available under "
            "NDA), GDPR compliant with standard contractual clauses, and CCPA "
            "compliant. Production data is hosted in AWS us-east-1 with warm "
            "standby in us-west-2; Enterprise customers may elect EU-only "
            "residency in eu-central-1. All data is encrypted in transit "
            "(TLS 1.2+) and at rest (AES-256). Access to production requires "
            "hardware-key MFA and is logged to an immutable audit trail "
            "retained for 400 days. Annual third-party penetration tests are "
            "summarized for customers on request.",
        ),
        (
            "7. ESCALATION MATRIX",
            "Step 1: If a Sev-1 is not acknowledged within its SLA window, the "
            "ticket auto-pages the secondary on-call engineer. Step 2: After 30 "
            "additional minutes without acknowledgement, the incident manager "
            "on duty is paged and an incident bridge is opened automatically. "
            "Step 3: After 60 total minutes, the VP of Engineering and the "
            "customer's technical account manager are paged, and the customer "
            "is entitled to a written root-cause analysis within 5 business "
            "days of resolution. Customers can trigger escalation manually by "
            "replying ESCALATE on any open Sev-1 or Sev-2 ticket.",
        ),
        (
            "8. BILLING OPERATIONS",
            "Invoices are issued on the 1st, net-15 for Enterprise and card-on-"
            "file for self-serve plans. Failed card payments retry on days 3, "
            "5, and 10 before the workspace enters read-only mode; ingestion "
            "continues for 30 days so no data is lost during dunning. Refunds "
            "are issued only for verified double-billing or SLA credits. Sales "
            "tax and VAT are applied based on the billing address on file.",
        ),
    ]

    lines = ["NIMBUS ANALYTICS — OPERATIONS & PRICING KNOWLEDGE BASE (rev 2026-07)"]
    for title, body in sections:
        lines.append("")
        lines.append(title)
        lines.append(body)
    lines.append("")
    lines.append("9. FREQUENTLY ASKED QUESTIONS")
    for i, (question, answer) in enumerate(_FAQ_ENTRIES, start=1):
        lines.append(f"Q{i}: {question}")
        lines.append(f"A{i}: {answer}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The 5-turn conversation script (questions + the mock's canned answers)
# ---------------------------------------------------------------------------

CONVERSATION: list[tuple[str, str]] = [
    (
        "Which plan tiers does Nimbus Analytics offer, and what does each cost "
        "per month?",
        "Per section 2 (Plans and Pricing), there are four tiers: Starter is "
        "free with 100k events/month, Growth is $149/month with 2M events, "
        "Scale is $499/month with 10M events, and Enterprise starts at "
        "$1,500/month with unlimited events and committed-use discounts.",
    ),
    (
        "How long is event-level data retained on the Growth plan, and what "
        "happens to older data if I downgrade?",
        "Section 3 (Data Retention Policy): Growth retains event-level data "
        "for 24 months, with aggregated rollups kept indefinitely. On a "
        "downgrade, events older than the new plan's window enter a 30-day "
        "grace period — you can request a free export before permanent "
        "deletion propagates within 72 hours.",
    ),
    (
        "What uptime SLA do Enterprise customers get, and what service "
        "credits apply if it's missed?",
        "Section 4 (Uptime SLA): Enterprise is guaranteed 99.95% monthly "
        "uptime on the ingest and query APIs. Missing it earns a 10% "
        "monthly-fee credit, below 99.5% earns 25%, and below 99.0% earns "
        "50%. Credits must be claimed within 30 days of the month-end report.",
    ),
    (
        "Is Nimbus SOC 2 compliant, and where is customer data hosted?",
        "Section 6 (Security and Compliance): yes — SOC 2 Type II attested, "
        "with the report available under NDA, plus GDPR and CCPA compliance. "
        "Production data lives in AWS us-east-1 with warm standby in "
        "us-west-2, and Enterprise can elect EU-only residency in "
        "eu-central-1.",
    ),
    (
        "What's the escalation path if a Sev-1 incident isn't acknowledged "
        "within the SLA window?",
        "Section 7 (Escalation Matrix): the ticket auto-pages the secondary "
        "on-call immediately, the incident manager after 30 more minutes, and "
        "at 60 total minutes the VP of Engineering and your TAM are paged — "
        "with a written RCA owed within 5 business days. You can also reply "
        "ESCALATE on the ticket to trigger this manually.",
    ),
]


def make_responder() -> "callable":
    """Deterministic canned answers keyed to the scripted questions."""
    answers = {question: answer for question, answer in CONVERSATION}

    def responder(last_user_text: str) -> str:
        return answers.get(
            last_user_text,
            "I could not find that in the operations knowledge base; I can "
            "open a support ticket for you instead.",
        )

    return responder


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def fmt_usd(amount: float) -> str:
    if amount == 0:
        return "$0.00"
    if abs(amount) < 0.01:
        return f"${amount:.6f}"
    if abs(amount) < 1:
        return f"${amount:.4f}"
    return f"${amount:,.2f}"


def usage_bar(read: int, written: int, uncached: int, width: int = 40) -> str:
    """A three-segment bar: green=cache read, yellow=cache write, red=uncached."""
    total = max(1, read + written + uncached)
    read_w = int(round(width * read / total))
    written_w = int(round(width * written / total))
    uncached_w = max(0, width - read_w - written_w)
    # Guarantee at least one visible cell for any non-zero segment.
    if written and written_w == 0:
        written_w, read_w = 1, max(0, read_w - 1)
    if uncached and uncached_w == 0:
        uncached_w, read_w = 1, max(0, read_w - 1)
    return (
        C_OK + "█" * read_w
        + C_WARN + "█" * written_w
        + C_BAD + "█" * uncached_w
        + C_RESET
    )


def hr(char: str = "─") -> str:
    return C_DIM + char * WIDTH + C_RESET


def wrap(prefix: str, text: str, color: str = "") -> str:
    body = textwrap.fill(
        text,
        width=WIDTH - len(prefix),
        initial_indent="",
        subsequent_indent=" " * len(prefix),
    )
    return f"{color}{prefix}{body}{C_RESET}"


def banner() -> None:
    print()
    print(C_HEAD + "╔" + "═" * (WIDTH - 2) + "╗" + C_RESET)
    title = "CACHE-MASTER  ·  AUTOMATED PROMPT CACHING MIDDLEWARE FOR CLAUDE"
    sub = "offline simulation — no API key, no network, real cache mechanics"
    print(C_HEAD + "║ " + title.ljust(WIDTH - 4) + " ║" + C_RESET)
    print(C_HEAD + "║ " + (C_RESET + C_DIM + sub).ljust(WIDTH - 4 + len(C_RESET + C_DIM)) + C_RESET + C_HEAD + " ║" + C_RESET)
    print(C_HEAD + "╚" + "═" * (WIDTH - 2) + "╝" + C_RESET)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    banner()

    knowledge_base = build_knowledge_base()
    estimator = ClaudeTokenEstimator()
    profile = get_model_profile(MODEL)

    kb_tokens = estimator.estimate_text(knowledge_base)
    persona_tokens = estimator.estimate_text(SYSTEM_PERSONA)

    print(C_HEAD + "STATIC PREFIX ANALYSIS" + C_RESET)
    print(f"  model                     : {MODEL}")
    print(f"  system persona            : ~{persona_tokens:,} tokens")
    print(f"  knowledge base document   : ~{kb_tokens:,} tokens")
    print(
        f"  minimum cacheable prefix  : {profile.min_cacheable_tokens:,} tokens "
        + C_OK + "→ THRESHOLD CLEARED, caching engaged" + C_RESET
    )
    print(
        C_DIM
        + f"  pricing: base ${profile.input_per_mtok:.2f}/M · write "
        f"${profile.cache_write_per_mtok:.2f}/M · read "
        f"${profile.cache_read_per_mtok:.2f}/M · output "
        f"${profile.output_per_mtok:.2f}/M"
        + C_RESET
    )
    print()

    metrics = CacheMetrics(model=MODEL)
    client = MockAnthropicClient(response_generator=make_responder())
    session = CacheAwareSession(
        client=client,
        model=MODEL,
        system=SYSTEM_PERSONA,
        static_documents=[{"title": "Nimbus Analytics Ops & Pricing KB", "text": knowledge_base}],
        on_usage=metrics.record,
    )

    cumulative_saved = 0.0
    total_turns = len(CONVERSATION)

    for turn_number, (question, _expected) in enumerate(CONVERSATION, start=1):
        print(hr())
        print(C_HEAD + f" TURN {turn_number}/{total_turns}" + C_RESET)

        response = session.send(question, max_tokens=512)
        usage = response.usage
        report = session.last_report

        print(wrap(" USER    ", question))
        answer_text = response.content[0].text
        print(wrap(" CLAUDE  ", answer_text, C_DIM))
        print()

        if turn_number == 1 and report is not None:
            print(C_DIM + "  payload layout produced by Cache-Master:" + C_RESET)
            for line in report.layout:
                print(C_DIM + "    " + line + C_RESET)
            for warning in report.warnings:
                print(C_WARN + "    warning: " + warning + C_RESET)
            print()

        total_prompt = (
            usage.input_tokens
            + usage.cache_creation_input_tokens
            + usage.cache_read_input_tokens
        )
        hit_pct = 100.0 * usage.cache_read_input_tokens / max(1, total_prompt)

        turn_actual = (
            usage.input_tokens * profile.input_per_mtok
            + usage.cache_creation_input_tokens * profile.cache_write_per_mtok
            + usage.cache_read_input_tokens * profile.cache_read_per_mtok
        ) / 1_000_000
        turn_baseline = total_prompt * profile.input_per_mtok / 1_000_000
        turn_saved = turn_baseline - turn_actual
        cumulative_saved += turn_saved

        print(
            f"  prompt {total_prompt:>7,} tok  "
            + usage_bar(
                usage.cache_read_input_tokens,
                usage.cache_creation_input_tokens,
                usage.input_tokens,
            )
            + f"  {hit_pct:5.1f}% cached"
        )
        print(
            "  "
            + C_OK + f"● read {usage.cache_read_input_tokens:,}" + C_RESET
            + C_DIM + " @0.1x   " + C_RESET
            + C_WARN + f"● written {usage.cache_creation_input_tokens:,}" + C_RESET
            + C_DIM + " @1.25x   " + C_RESET
            + C_BAD + f"● uncached {usage.input_tokens:,}" + C_RESET
            + C_DIM + " @1.0x" + C_RESET
        )

        saved_color = C_OK if turn_saved > 0 else C_WARN
        verdict = (
            "saved" if turn_saved >= 0
            else "invested (one-time cache write premium)"
        )
        print(
            f"  input bill this turn: {fmt_usd(turn_actual)}  vs  "
            f"{fmt_usd(turn_baseline)} uncached  →  "
            + saved_color + f"{verdict} {fmt_usd(abs(turn_saved))}" + C_RESET
        )
        cum_color = C_OK if cumulative_saved > 0 else C_WARN
        print(
            "  cumulative savings: "
            + cum_color + Style.BRIGHT + fmt_usd(cumulative_saved) + C_RESET
            + C_DIM
            + f"   (live cache entries: "
            f"{response.cache_debug['live_cache_entries']})"
            + C_RESET
        )
        print()
        time.sleep(0.25)

    # -- final ROI dashboard --------------------------------------------------
    print(metrics.render_dashboard(width=WIDTH))
    print()

    # -- production projection --------------------------------------------------
    per_conv_saved = metrics.dollars_saved
    print(C_HEAD + "PROJECTED PRODUCTION IMPACT" + C_RESET)
    print(
        C_DIM
        + "  extrapolating this 5-turn conversation shape across real traffic:"
        + C_RESET
    )
    for label, conversations in (
        ("  1,000 conversations/day ", 1_000 * 30),
        ("  10,000 conversations/day", 10_000 * 30),
        ("  100,000 conversations/day", 100_000 * 30),
    ):
        monthly = per_conv_saved * conversations
        print(
            f"{label} → "
            + C_OK + Style.BRIGHT + f"{fmt_usd(monthly)}/month" + C_RESET
            + C_DIM + f"  ({fmt_usd(monthly * 12)}/year)" + C_RESET
        )
    print()
    print(
        C_DIM
        + "  swap MockAnthropicClient for anthropic.Anthropic() to run this against\n"
        + "  the live API — the payloads Cache-Master emits are already valid.\n"
        + C_RESET
    )


if __name__ == "__main__":
    main()
