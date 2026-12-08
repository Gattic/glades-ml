#!/usr/bin/env python3
"""Repair duplicated-body JSON fixture (test4.json) into artifacts/qnn-datasets."""

import hashlib
import json
import sys
from pathlib import Path

DEFAULT_SRC = Path("/home/robert/dev/Gattic/datasets/json/test4.json")
DEFAULT_DST = Path("/home/robert/dev/glades-ml/artifacts/qnn-datasets/test4_fixed.json")


def repair_json(src: Path, dst: Path) -> dict:
    raw = src.read_text(encoding="utf-8")
    if not (raw.startswith("{") and raw.endswith("}")):
        raise ValueError(f"{src} does not start with '{{' and end with '}}'")

    inner = raw[1:-1]
    if len(inner) % 2 != 0:
        raise ValueError(f"Inner payload length {len(inner)} is not even; cannot split evenly")

    mid = len(inner) // 2
    first_half = inner[:mid]
    second_half = inner[mid:]
    if first_half != second_half:
        raise ValueError(f"Halves at inner midpoint {mid} (raw index {mid + 1}) are not identical")

    fixed_text = "{" + first_half + "}"
    # Validate before writing
    json.loads(fixed_text)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(fixed_text, encoding="utf-8")

    # Re-read from disk and validate via json.load
    with dst.open("r", encoding="utf-8") as fp:
        parsed = json.load(fp)

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(parsed).__name__}")

    sha256_prefix = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    print(f"Source: {src} ({len(raw)} bytes)")
    print(f"Split: inner length={len(inner)}, midpoint={mid} (halves identical)")
    print(f"Output: {dst} ({dst.stat().st_size} bytes, sha256={sha256_prefix})")
    print("Validation: json.load PASS")
    print("Per-symbol counts:")
    total = 0
    for symbol, records in parsed.items():
        count = len(records) if hasattr(records, "__len__") else 1
        total += count
        print(f"  {symbol}: {count}")
    print(f"Total symbols: {len(parsed)}, total records: {total}")
    return parsed


def main() -> int:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DST
    repair_json(src, dst)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
