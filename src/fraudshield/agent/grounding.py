"""Post-hoc check that an answer only cites identifiers and rupee amounts found in the evidence."""

import re

_IDS = re.compile(r"\b(?:T\d{7}|A[0-9A-F]{10}|C\d{5}|X\d{5}|M\d{5}|D\d{6})\b")
_INR = re.compile(r"(?:INR|₹|Rs\.?)\s?(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)


def _numbers(obj):
    """All numbers in a nested structure, including those written inside strings."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _numbers(v)
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield float(obj)
    elif isinstance(obj, str):
        for m in _INR.findall(obj):
            yield float(m.replace(",", ""))


def _ids(obj) -> set[str]:
    return set(_IDS.findall(str(obj)))


def check(answer: str, evidence: list[dict]) -> dict:
    """List citations that cannot be traced to a tool result. Tool *inputs* do not count as proof."""
    results = [e["result"] for e in evidence]
    known = _ids(results)
    cited = _ids(answer)
    numbers = {round(n) for n in _numbers(results)}
    amounts = {m for m in _INR.findall(answer)
               if not any(round(float(m.replace(",", ""))) + d in numbers for d in (-1, 0, 1))}
    bad_ids = sorted(cited - known)
    return {"grounded": not bad_ids and not amounts, "ids_verified": len(cited & known),
            "unverified_ids": bad_ids, "unverified_amounts": sorted(amounts)}
