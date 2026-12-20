"""Cross-platform comparison of derived numbers in a hash-pinned CSV archive."""

import csv
from hashlib import sha256
from io import StringIO
from math import isfinite, nextafter


def compare_rows(expected, observed, derived_fields):
    """Report one-step differences in named float columns. Everything else must agree."""
    if not observed or len(expected) != len(observed):
        raise ValueError("Unexpected row count")
    changes = []
    for line, (before, after) in enumerate(zip(expected, observed, strict=True), 2):
        if list(before) != list(after) or not set(derived_fields).issubset(before):
            raise ValueError(f"Unexpected columns at line {line}")
        for key, text in before.items():
            value = after[key]
            if key not in derived_fields or text == "":
                if text != str(value):
                    raise ValueError(f"Changed {key} at line {line}")
                continue
            original = float(text)
            if not isinstance(value, float) or not isfinite(original) or not isfinite(value):
                raise ValueError(f"Invalid {key} at line {line}")
            if value != original:
                if nextafter(original, value) != value:
                    raise ValueError(f"Changed {key} at line {line}")
                changes.append((line, key, original, value))
    return changes


def verify_derived_csv(path, digest, rows, derived_fields):
    """Verify immutable archived bytes before checking recomputed values."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected archive digest for {path.name}")
    expected = list(csv.DictReader(StringIO(raw.decode("utf-8"))))
    changes = compare_rows(expected, rows, derived_fields)
    print(f"Verified {len(rows)} rows in {path.name}, {len(changes)} adjacent-float differences")
    for line, field, original, value in changes:
        print(f"line {line} {field} {original!r} -> {value!r}")
