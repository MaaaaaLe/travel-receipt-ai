"""Excel export for an expense report."""

from __future__ import annotations

from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from .policy import decide
from .schema import Receipt, Trip

HEADERS = ["#", "Date", "Merchant", "Category", "Amount", "Currency", "Policy outcome", "Policy notes", "Model notes", "File"]


def build_workbook(trip: Trip, items: list[tuple[Receipt, str]]) -> bytes:
    """items: (receipt, original file name). Returns .xlsx bytes."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Receipts"
    ws.append([f"Trip: {trip.name}", trip.destination, str(trip.start_date or ""), str(trip.end_date or "")])
    ws["A1"].font = Font(bold=True)
    ws.append([])
    ws.append(HEADERS)
    for cell in ws[3]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="EFE8D8")

    ordered = sorted(items, key=lambda it: it[0].date or "")
    totals: dict[str, float] = {}
    for i, (r, file_name) in enumerate(ordered, start=1):
        d = decide(r)
        ws.append([
            i, r.date or "", r.merchant, r.category.value, r.amount, r.currency,
            d.outcome.value, "; ".join(d.reasons), r.notes, file_name,
        ])
        if r.amount is not None and r.currency:
            totals[r.currency] = totals.get(r.currency, 0) + r.amount

    ws.append([])
    for cur, total in sorted(totals.items()):
        ws.append(["", "", "Total", "", round(total, 2), cur])
        ws.cell(row=ws.max_row, column=3).font = Font(bold=True)

    for col, width in zip("ABCDEFGHIJ", (5, 12, 30, 14, 12, 9, 15, 40, 40, 24)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A4"

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()
