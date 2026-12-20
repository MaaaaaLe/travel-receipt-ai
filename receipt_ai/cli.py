"""Command line: extract one or more receipt images and print JSON.

    python -m receipt_ai.cli path/to/receipt.jpg [more.jpg ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .extract import Extractor, client_from_env
from .policy import decide


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    extractor = Extractor(client_from_env())
    for path in argv:
        receipt = extractor.extract(Path(path).read_bytes())
        decision = decide(receipt)
        print(json.dumps({
            "file": path,
            "receipt": receipt.model_dump(mode="json"),
            "policy": {"outcome": decision.outcome.value, "reasons": decision.reasons},
        }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
