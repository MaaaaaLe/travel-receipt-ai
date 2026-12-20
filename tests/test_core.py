import json
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from openpyxl import load_workbook

from receipt_ai.api import create_app
from receipt_ai.extract import ExtractionError, Extractor, parse_json_object
from receipt_ai.policy import Outcome, decide
from receipt_ai.schema import Category, Receipt, normalise_date


class FakeClient:
    """Returns canned replies in order, recording the turns it was sent."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete(self, image_b64, media_type, messages):
        self.calls.append(messages)
        return self.replies.pop(0)


GOOD = json.dumps({
    "merchant": "Little Lane Cafe", "amount": "1,234.50", "currency": "aud",
    "date": "23/03/2026", "category": "meal", "has_alcohol": False, "confidence": "high", "notes": "",
})


def test_parse_json_with_fences_and_chatter():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_object('Sure! Here it is: {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(ValueError):
        parse_json_object("no json here")


@pytest.mark.parametrize("raw,want", [
    ("2026-03-23", "2026-03-23"),
    ("23/03/2026", "2026-03-23"),
    ("2026.03.23", "2026-03-23"),
    ("23.03.2026", "2026-03-23"),
    ("03/23/2026", "2026-03-23"),  # only valid month-first
    ("not a date", None),
])
def test_normalise_date(raw, want):
    assert normalise_date(raw) == want


def test_receipt_cleans_model_output():
    r = Receipt.model_validate(json.loads(GOOD))
    assert r.amount == 1234.5 and r.currency == "AUD" and r.date == "2026-03-23"
    assert Receipt.model_validate({"category": "entertain"}).category == Category.entertainment
    assert Receipt.model_validate({"category": "???", "currency": "XYZ"}).category == Category.other


def test_extractor_retries_once_with_error_feedback():
    client = FakeClient("I could not read it", GOOD)
    r = Extractor(client).extract(b"\xff\xd8fake-jpeg")
    assert r.merchant == "Little Lane Cafe"
    assert len(client.calls) == 2
    assert "could not be used" in client.calls[1][-1]["text"]


def test_extractor_gives_up_after_retries():
    with pytest.raises(ExtractionError):
        Extractor(FakeClient("nope", "still nope")).extract(b"x")


def test_policy_outcomes():
    base = dict(merchant="m", amount=20, currency="AUD", date="2026-03-23", confidence="high")
    assert decide(Receipt(**base, category="meal")).outcome == Outcome.auto_approve
    assert decide(Receipt(**base, category="entertainment")).outcome == Outcome.needs_reason
    assert decide(Receipt(**base, category="meal", has_alcohol=True)).outcome == Outcome.needs_reason
    assert decide(Receipt(**{**base, "amount": 900}, category="lodging")).outcome == Outcome.needs_review
    assert decide(Receipt(**{**base, "confidence": "low"}, category="meal")).outcome == Outcome.needs_review
    assert decide(Receipt(**{**base, "date": None}, category="meal")).outcome == Outcome.needs_review


def test_api_flow_upload_edit_export():
    client = FakeClient(GOOD, "garbage", "garbage")
    app = create_app(lambda: Extractor(client))
    http = TestClient(app)

    trip = http.post("/api/trips", json={"name": "Melbourne visit", "destination": "Melbourne"}).json()
    files = [("files", ("a.jpg", b"\xff\xd8a", "image/jpeg")), ("files", ("b.jpg", b"\xff\xd8b", "image/jpeg"))]
    rows = http.post(f"/api/trips/{trip['id']}/receipts", files=files).json()
    assert [r["status"] for r in rows] == ["done", "error"]
    assert rows[0]["policy"]["outcome"] == "needs_review"  # 1,234.50 AUD is over the limit
    assert "over the" in rows[0]["policy"]["reasons"][0]

    fixed = http.patch(f"/api/receipts/{rows[1]['id']}", json={
        "merchant": "Corner Tap", "amount": 40, "currency": "AUD", "date": "2026-03-24",
        "category": "entertainment", "confidence": "high",
    }).json()
    assert fixed["status"] == "done" and fixed["policy"]["outcome"] == "needs_reason"

    xlsx = http.get(f"/api/trips/{trip['id']}/export.xlsx")
    assert xlsx.status_code == 200
    ws = load_workbook(BytesIO(xlsx.content)).active
    merchants = [ws.cell(row=i, column=3).value for i in range(4, 6)]
    assert merchants == ["Little Lane Cafe", "Corner Tap"]
