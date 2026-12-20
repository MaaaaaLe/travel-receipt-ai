"""Generate synthetic receipt images with known ground truth.

Real receipts contain personal data, so the repo ships a generator instead.
Each receipt is drawn with Pillow, slightly rotated and blurred, and its true
fields are written to labels.jsonl.

    python eval/make_synthetic.py --n 60 --out eval/data
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/Library/Fonts/Courier New.ttf",
    "C:/Windows/Fonts/cour.ttf",
]

# Each template: currency, symbol, date format, address line, category, items.
TEMPLATES = [
    dict(cur="AUD", sym="$", fmt="%d/%m/%Y", addr="{n} Collins St, Melbourne VIC 3000", cat="meal", alcohol=False,
         names=["Little Lane Cafe", "Brunswick Espresso", "Degraves Kitchen"],
         items=[("Flat White", 5.5), ("Smashed Avo", 23.0), ("Banana Bread", 7.5), ("Long Black", 5.0)]),
    dict(cur="AUD", sym="$", fmt="%d/%m/%Y", addr="{n} Flinders Ln, Melbourne VIC 3000", cat="entertainment", alcohol=True,
         names=["The Corner Tap", "Laneway Bistro", "Southbank Grill"],
         items=[("Steak Frites", 38.0), ("Pint Lager", 12.0), ("Glass Shiraz", 14.0), ("Chips", 9.0)]),
    dict(cur="AUD", sym="$", fmt="%d/%m/%Y", addr="Melbourne Airport VIC 3045", cat="transport", alcohol=False,
         names=["Metro Cabs", "Airport Shuttle Co."],
         items=[("Fare", 62.4), ("Airport fee", 4.85), ("Booking fee", 2.0)]),
    dict(cur="KRW", sym="₩", fmt="%Y.%m.%d", addr="{n} Teheran-ro, Gangnam-gu, Seoul", cat="transport", alcohol=False,
         names=["Seoul Taxi Co.", "City Rail Seoul"],
         items=[("Fare", 18400), ("Toll", 1800)]),
    dict(cur="KRW", sym="₩", fmt="%Y-%m-%d", addr="{n} Sejong-daero, Jung-gu, Seoul", cat="meal", alcohol=False,
         names=["Hanok Table", "Myeongdong Noodle House"],
         items=[("Bibimbap", 12000), ("Cold Noodles", 13000), ("Dumplings", 9000)]),
    dict(cur="USD", sym="$", fmt="%m/%d/%Y", addr="{n} Market St, San Francisco, CA 94105", cat="lodging", alcohol=False,
         names=["Bayview Hotel", "Union Square Suites"],
         items=[("Room 1 night", 289.0), ("City tax", 41.9), ("Resort fee", 25.0)]),
    dict(cur="JPY", sym="¥", fmt="%Y/%m/%d", addr="{n}-chome Umeda, Kita-ku, Osaka", cat="other", alcohol=False,
         names=["Corner Mart Umeda", "Daily Mart Namba"],
         items=[("Onigiri", 160), ("Green tea", 140), ("Umbrella", 780)]),
    dict(cur="EUR", sym="€", fmt="%d.%m.%Y", addr="Friedrichstrasse {n}, 10117 Berlin", cat="supplies", alcohol=False,
         names=["Office Point", "Papierhaus Mitte"],
         items=[("A4 paper 500", 6.9), ("Pens x10", 4.5), ("Notebook", 3.2), ("Stapler", 8.9)]),
]


def _font(size: int):
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def _money(x: float, cur: str) -> str:
    return f"{x:,.0f}" if cur in ("KRW", "JPY") else f"{x:,.2f}"


def make_one(rng: random.Random, idx: int, out: Path) -> dict:
    t = rng.choice(TEMPLATES)
    merchant = rng.choice(t["names"])
    day = date(2026, 1, 1) + timedelta(days=rng.randint(0, 330))
    if t["fmt"] == "%m/%d/%Y":  # keep US dates unambiguous for scoring
        day = day.replace(day=max(day.day, 13))
    lines = rng.sample(t["items"], k=rng.randint(2, len(t["items"])))
    if t["alcohol"] and not any(n.startswith(("Pint", "Glass")) for n, _ in lines):
        lines.append(t["items"][1])
    priced = [(name, qty, price * qty) for name, price in lines for qty in [rng.randint(1, 2)]]
    total = round(sum(p for _, _, p in priced), 2)

    font, big = _font(18), _font(24)
    W, H = 460, 260 + 30 * len(priced)
    img = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(img)
    y = 20
    d.text((W // 2, y), merchant.upper(), font=big, fill=(20, 20, 20), anchor="ma"); y += 36
    d.text((W // 2, y), t["addr"].format(n=rng.randint(1, 400)), font=font, fill=(60, 60, 60), anchor="ma"); y += 28
    d.text((20, y), f"Date: {day.strftime(t['fmt'])}   Time: {rng.randint(7, 22):02d}:{rng.randint(0, 59):02d}", font=font, fill=(30, 30, 30)); y += 34
    for name, qty, price in priced:
        d.text((20, y), f"{qty} x {name}", font=font, fill=(30, 30, 30))
        d.text((W - 20, y), _money(price, t["cur"]), font=font, fill=(30, 30, 30), anchor="ra"); y += 30
    d.line((20, y, W - 20, y), fill=(120, 120, 120)); y += 12
    d.text((20, y), "TOTAL", font=big, fill=(10, 10, 10))
    d.text((W - 20, y), f"{t['sym']}{_money(total, t['cur'])}", font=big, fill=(10, 10, 10), anchor="ra"); y += 40
    d.text((W // 2, y), "Thank you!", font=font, fill=(90, 90, 90), anchor="ma")

    img = img.rotate(rng.uniform(-3, 3), expand=True, fillcolor=(205, 200, 190))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.8)))
    name = f"receipt_{idx:03d}.jpg"
    img.save(out / name, quality=rng.randint(70, 92))
    return {
        "file": name, "merchant": merchant, "amount": total, "currency": t["cur"],
        "date": day.isoformat(), "category": t["cat"], "has_alcohol": t["alcohol"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="eval/data")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for i in range(args.n):
            f.write(json.dumps(make_one(rng, i, out), ensure_ascii=False) + "\n")
    print(f"wrote {args.n} receipts to {out}")


if __name__ == "__main__":
    main()
