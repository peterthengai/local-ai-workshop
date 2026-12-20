"""Bounded, whole-record context selection. Treat retrieved text as data."""

import json
import re

# Mixed alphanumeric references only. Pure numbers, dates and times are not identifiers.
REF = re.compile(r"(?<![\w-])(?:[A-Za-z]{1,18}-?\d[\w-]*)(?![\w-])")


def ids(text):
    return tuple(dict.fromkeys(m.group().casefold() for m in REF.finditer(text)))


def pack(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def ordered(query, rows):
    """Match complete identifiers in text, never infer facts from labels or sort order."""
    wanted = set(ids(query))
    if not wanted:
        return list(rows)

    def rank(row):
        body = row.get("body", row.get("excerpt", ""))
        refs = set(ids(body)) if isinstance(body, str) else set()
        return 0 if wanted & refs else (2 if refs else 1)

    return sorted(rows, key=rank)


def evidence(query, rows, limit=2800):
    """Return intact rows within a serialized character budget, preserving provenance."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        if len(pack(rows)) <= limit:
            return rows
        return {"omitted": True, "refine": True}
    chosen = []
    ranked = ordered(query, rows)
    refs = set(ids(query))
    if refs and all("source" in r and "body" in r for r in ranked):
        # Only flag a competing reference. Unscoped supporting rows are still evidence.
        ranked = [
            dict(r, scope="different reference")
            if ids(r["body"]) and not refs.intersection(ids(r["body"]))
            else r
            for r in ranked
        ]
    if len(pack(ranked)) <= limit:
        return ranked
    for row in ranked:
        if len(pack([*chosen, row])) <= limit - 64:
            chosen.append(row)
    if len(chosen) == len(rows):
        return chosen
    return {"records": chosen, "omitted": len(rows) - len(chosen), "refine": True}
