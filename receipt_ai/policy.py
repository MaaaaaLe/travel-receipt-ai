"""Expense policy rules: decide what happens to each receipt after extraction.

The model reads the receipt; plain code decides what the company rule says.
Keeping the decision out of the model makes it auditable and easy to change.

Every receipt gets one of three outcomes:

* ``auto_approve``  - low-risk spend that can be submitted without review
* ``needs_reason``  - the traveller must add attendees or a business purpose
* ``needs_review``  - a person must look at it (missing data, low confidence, over limit)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .schema import Category, Confidence, Receipt


class Outcome(str, Enum):
    auto_approve = "auto_approve"
    needs_reason = "needs_reason"
    needs_review = "needs_review"


@dataclass
class Policy:
    # Per-receipt limits in each currency; anything above goes to review.
    limits: dict[str, float] = field(default_factory=lambda: {"KRW": 300_000, "AUD": 300, "USD": 200, "EUR": 200})
    # Categories that always need a business reason (e.g. who attended).
    reason_required: set[Category] = field(default_factory=lambda: {Category.entertainment})
    # Categories that can never be auto-approved.
    always_review: set[Category] = field(default_factory=set)


@dataclass
class Decision:
    outcome: Outcome
    reasons: list[str]


def decide(receipt: Receipt, policy: Policy | None = None) -> Decision:
    policy = policy or Policy()
    reasons: list[str] = []

    if receipt.amount is None or not receipt.date or not receipt.currency:
        reasons.append("amount, date or currency could not be read")
    if receipt.confidence == Confidence.low:
        reasons.append("model confidence is low")
    limit = policy.limits.get(receipt.currency)
    if receipt.amount is not None and limit is not None and receipt.amount > limit:
        reasons.append(f"amount {receipt.amount:,.2f} {receipt.currency} is over the {limit:,.0f} limit")
    if receipt.category in policy.always_review:
        reasons.append(f"category '{receipt.category.value}' always needs review")
    if reasons:
        return Decision(Outcome.needs_review, reasons)

    if receipt.category in policy.reason_required or receipt.has_alcohol:
        why = "alcohol on the receipt" if receipt.has_alcohol else f"category '{receipt.category.value}'"
        return Decision(Outcome.needs_reason, [f"{why}: add attendees and business purpose"])

    return Decision(Outcome.auto_approve, [])
