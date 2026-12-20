"""Data model for a receipt extracted by a vision-language model."""

from __future__ import annotations

import re
from datetime import date, datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    meal = "meal"            # restaurant or cafe, no alcohol
    transport = "transport"  # taxi, train, fuel, parking
    lodging = "lodging"      # hotel, serviced apartment
    entertainment = "entertainment"  # restaurant or bar with alcohol
    supplies = "supplies"    # office supplies, stationery
    other = "other"          # groceries, convenience store, laundry, anything else


class Confidence(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


ISO_CURRENCIES = {
    "AUD", "KRW", "USD", "JPY", "EUR", "GBP", "CNY", "SGD", "HKD", "THB", "VND", "RON", "CAD", "NZD",
}

# Accepted date layouts, tried in order. Day-first comes before month-first because
# most receipts outside the US print DD/MM/YYYY; the prompt asks the model to
# normalise, and this is the safety net when it does not.
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%m/%d/%Y")


def normalise_date(value: str | None) -> str | None:
    """Return the date as YYYY-MM-DD, or None if it cannot be parsed."""
    if not value:
        return None
    text = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def normalise_amount(value) -> float | None:
    """Turn '1,234.50', '$12.00' or 12 into a float."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = re.sub(r"[^\d.\-]", "", str(value))
    try:
        return float(cleaned)
    except ValueError:
        return None


class Receipt(BaseModel):
    """Fields the model must return for one receipt image."""

    merchant: str = Field(default="", description="Brand, plus ' - branch' when a branch is printed")
    amount: float | None = Field(default=None, description="Total paid, as a number")
    currency: str = Field(default="", description="ISO 4217 code")
    date: str | None = Field(default=None, description="YYYY-MM-DD")
    category: Category = Category.other
    has_alcohol: bool = False
    confidence: Confidence = Confidence.medium
    notes: str = ""

    @field_validator("amount", mode="before")
    @classmethod
    def _amount(cls, v):
        return normalise_amount(v)

    @field_validator("date", mode="before")
    @classmethod
    def _date(cls, v):
        return normalise_date(v)

    @field_validator("currency", mode="before")
    @classmethod
    def _currency(cls, v):
        code = (v or "").strip().upper()
        return code if code in ISO_CURRENCIES else ""

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, v):
        aliases = {"entertain": "entertainment", "supply": "supplies", "etc": "other"}
        v = (v or "other").strip().lower()
        v = aliases.get(v, v)
        return v if v in Category.__members__ else "other"


class Trip(BaseModel):
    id: str
    name: str
    destination: str = ""
    start_date: date | None = None
    end_date: date | None = None
    purpose: str = ""
