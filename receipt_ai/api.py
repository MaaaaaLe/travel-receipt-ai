"""HTTP API and static web UI.

Storage is in memory to keep the demo to one command. Swapping in SQLite or
Postgres only touches the ``Store`` class.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from .export import build_workbook
from .extract import ExtractionError, Extractor, client_from_env
from .policy import decide
from .schema import Receipt, Trip

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_IMAGE_BYTES = 5 * 1024 * 1024


class TripIn(BaseModel):
    name: str
    destination: str = ""
    start_date: str | None = None
    end_date: str | None = None
    purpose: str = ""


@dataclass
class StoredReceipt:
    id: str
    trip_id: str
    file_name: str
    status: str  # "done" or "error"
    receipt: Receipt = field(default_factory=Receipt)
    error: str = ""

    def view(self) -> dict:
        d = decide(self.receipt) if self.status == "done" else None
        return {
            "id": self.id,
            "trip_id": self.trip_id,
            "file_name": self.file_name,
            "status": self.status,
            "error": self.error,
            "receipt": self.receipt.model_dump(mode="json"),
            "policy": {"outcome": d.outcome.value, "reasons": d.reasons} if d else None,
        }


class Store:
    def __init__(self) -> None:
        self.trips: dict[str, Trip] = {}
        self.receipts: dict[str, StoredReceipt] = {}


def create_app(extractor_factory: Callable[[], Extractor] | None = None) -> FastAPI:
    app = FastAPI(title="Travel Receipt AI")
    store = Store()
    factory = extractor_factory or (lambda: Extractor(client_from_env()))
    state: dict[str, Extractor] = {}

    def extractor() -> Extractor:
        if "x" not in state:
            state["x"] = factory()
        return state["x"]

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/trips")
    def list_trips() -> list[dict]:
        return [t.model_dump(mode="json") for t in store.trips.values()]

    @app.post("/api/trips", status_code=201)
    def create_trip(body: TripIn) -> dict:
        trip = Trip(id=uuid.uuid4().hex[:10], **body.model_dump())
        store.trips[trip.id] = trip
        return trip.model_dump(mode="json")

    def _trip(trip_id: str) -> Trip:
        if trip_id not in store.trips:
            raise HTTPException(404, "trip not found")
        return store.trips[trip_id]

    @app.get("/api/trips/{trip_id}/receipts")
    def list_receipts(trip_id: str) -> list[dict]:
        _trip(trip_id)
        return [r.view() for r in store.receipts.values() if r.trip_id == trip_id]

    @app.post("/api/trips/{trip_id}/receipts", status_code=201)
    def upload(trip_id: str, files: list[UploadFile] = File(...)) -> list[dict]:
        _trip(trip_id)
        out = []
        for f in files:
            data = f.file.read()
            item = StoredReceipt(id=uuid.uuid4().hex[:10], trip_id=trip_id, file_name=f.filename or "receipt", status="done")
            if len(data) > MAX_IMAGE_BYTES:
                item.status, item.error = "error", "image is larger than 5 MB"
            else:
                try:
                    item.receipt = extractor().extract(data)
                except (ExtractionError, Exception) as exc:  # network errors included
                    item.status, item.error = "error", str(exc)[:300]
            store.receipts[item.id] = item
            out.append(item.view())
        return out

    @app.patch("/api/receipts/{receipt_id}")
    def edit(receipt_id: str, patch: dict) -> dict:
        """Manual correction. Also turns a failed extraction into a usable row."""
        item = store.receipts.get(receipt_id)
        if not item:
            raise HTTPException(404, "receipt not found")
        merged = {**item.receipt.model_dump(mode="json"), **patch}
        item.receipt = Receipt.model_validate(merged)
        item.status, item.error = "done", ""
        return item.view()

    @app.delete("/api/receipts/{receipt_id}", status_code=204)
    def delete(receipt_id: str) -> Response:
        store.receipts.pop(receipt_id, None)
        return Response(status_code=204)

    @app.get("/api/trips/{trip_id}/export.xlsx")
    def export(trip_id: str) -> Response:
        trip = _trip(trip_id)
        items = [(r.receipt, r.file_name) for r in store.receipts.values() if r.trip_id == trip_id and r.status == "done"]
        if not items:
            raise HTTPException(400, "no processed receipts to export")
        body = build_workbook(trip, items)
        return Response(
            body,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="trip-{trip_id}.xlsx"'},
        )

    return app


app = create_app()
