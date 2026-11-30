"""Work out which dish a guest means — pure functions, no I/O, easy to test.

Guests rarely type a dish's exact name: "chilli paneer", "the lotus one",
"galauti", "tell me about the second one". `resolve` handles, in order:

1. Ordinals ("first", "2nd", "last") against the dishes on screen.
2. No dish named ("tell me more about it") → the one dish on screen, or ask.
3. Fuzzy name match — first among the dishes on screen, then the whole menu.
   Typos and partial names score high; two near-equal matches
   ("paneer tikka" → Peshawari *and* Mirchwala) come back as ambiguous so the
   waiter asks instead of guessing.
"""
import re
from difflib import SequenceMatcher

ACCEPT = 0.75      # minimum score to treat a dish as a match
TIE_MARGIN = 0.03  # matches this close to the best are "also possible"
MAX_CHOICES = 3

# Words that carry no dish identity.
STOPWORDS = {
    "a", "an", "the", "one", "ones", "dish", "item", "about", "of", "your", "you",
    "this", "that", "these", "those", "it", "me", "tell", "what", "whats", "is",
    "in", "please", "more", "info", "details", "describe", "explain", "and",
}

ORDINALS = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3, "fifth": 4, "5th": 4, "last": -1,
}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


def _tokens(text: str) -> list[str]:
    return [t for t in _norm(text).split() if t not in STOPWORDS]


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def score(query: str, name: str) -> float:
    """0..1 — how well `query` names the dish `name`."""
    q_tokens, n_tokens = _tokens(query), _norm(name).split()
    if not q_tokens or not n_tokens:
        return 0.0
    if " ".join(q_tokens) == " ".join(n_tokens):
        return 1.0

    # How well each query word matches its closest word in the dish name
    # (fuzzy, so "galauti" still matches "galouti").
    best = [max(_ratio(q, n) for n in n_tokens) for q in q_tokens]
    q_cov = sum(b for b in best if b >= 0.8) / len(q_tokens)
    # How much of the dish name the guest covered — breaks ties in favour of
    # "Chilli Paneer" over a longer "Chilli Paneer Dry Special".
    n_cov = sum(1 for n in n_tokens if max(_ratio(q, n) for q in q_tokens) >= 0.8) / len(n_tokens)
    words = 0.9 * q_cov + 0.1 * n_cov

    # Whole-string similarity catches joined / split words ("chillipaneer").
    whole = _ratio(" ".join(q_tokens), " ".join(n_tokens))
    return max(words, whole)


def _best(query: str, rows: list[dict]) -> list[dict]:
    """Rows that match `query` well enough, best first; >1 means ambiguous."""
    scored = sorted(((score(query, r["name"]), r) for r in rows), key=lambda x: -x[0])
    if not scored or scored[0][0] < ACCEPT:
        return []
    top = scored[0][0]
    if top == 1.0:
        return [scored[0][1]]
    return [r for s, r in scored if s >= ACCEPT and s >= top - TIE_MARGIN][:MAX_CHOICES]


def _ordinal(text: str) -> int | None:
    for word in _norm(text).split():
        if word in ORDINALS:
            return ORDINALS[word]
    return None


def resolve(guest_text: str, dish: str | None, menu: list[dict], shown_ids: list[int]):
    """Return (status, rows).

    status: "found"     rows = [the dish]
            "ambiguous" rows = dishes to choose between (may be empty: ask which)
            "not_found" rows = []
    """
    by_id = {r["id"]: r for r in menu}
    shown = [by_id[i] for i in shown_ids if i in by_id]

    if shown:
        idx = _ordinal(guest_text)
        if idx is not None and -len(shown) <= idx < len(shown):
            return "found", [shown[idx]]

    if not _tokens(dish or ""):
        if len(shown) == 1:
            return "found", shown
        return "ambiguous", shown[:5]

    if shown:
        hits = _best(dish, shown)
        if len(hits) == 1:
            return "found", hits
        if hits:
            return "ambiguous", hits

    hits = _best(dish, menu)
    if len(hits) == 1:
        return "found", hits
    if hits:
        return "ambiguous", hits
    return "not_found", []
