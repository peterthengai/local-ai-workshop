"""Small offline collections. No database or background indexer."""

from collections import Counter
import json
import math
from pathlib import Path
import re

from .records import ids


def read_rows(path):
    with Path(path).open("rb") as source:
        raw = source.read(4_194_305)
    if len(raw) > 4_194_304:
        raise ValueError("Collection exceeds 4 MiB")
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not 1 <= len(rows) <= 2000:
        raise ValueError("Use 1 to 2000 passages")
    for item in rows:
        if (
            not isinstance(item, dict)
            or set(item) != {"source", "body"}
            or not all(isinstance(v, str) and v.strip() for v in item.values())
            or len(item["body"]) > 8192
            or len(item["source"]) > 128
        ):
            raise ValueError("Use short source and body strings")
    if len({r["source"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source labels")
    return rows


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def lexical(rows, query):
    docs = [Counter(tokens(r["body"])) for r in rows]
    df = Counter(word for doc in docs for word in doc)
    avg = sum(sum(doc.values()) for doc in docs) / len(rows) or 1
    terms = set(tokens(query))
    scores = {}
    for i, doc in enumerate(docs):
        factor = 1.5 * (0.25 + 0.75 * sum(doc.values()) / avg)
        scores[i] = sum(
            math.log((len(docs) + 1) / (df[w] + 0.5)) * doc[w] * 2.5 / (doc[w] + factor)
            for w in terms
            if doc[w]
        )
    return sorted((i for i in scores if scores[i]), key=lambda i: -scores[i])


def unit(vector):
    norm = math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding")
    return [x / norm for x in vector]


def rank(rows, query, embed=None, q_prefix="", d_prefix=""):
    lists = [lexical(rows, query)]
    if embed:
        q = unit(embed(q_prefix + query))
        scores = []
        for row in rows:
            v = unit(embed(d_prefix + row["body"]))
            scores.append(sum(x * y for x, y in zip(q, v, strict=True)))
        lists.append(sorted(range(len(rows)), key=lambda i: -scores[i]))
    fused = Counter()
    for order in lists:
        for k, i in enumerate(order, 1):
            fused[i] += 1 / (60 + k)
    wanted = set(ids(query))

    def order(i):
        refs = set(ids(rows[i]["body"]))
        return (-len(wanted & refs), -fused[i], i)

    return [rows[i] for i in sorted(fused, key=order)]
