"""Shared evidence checks for `critic` and `citation_checker`.

Both layers ask the same question the frozen scorer asks
(`arena.scorer._supports`): is this claim a quotation of ONE LINE of a
document, compared after the scorer's own normalisation? Matching more
strictly than the scorer deletes claims it would credit — a real model's
lower-cased or re-spaced quotation — so the normalisation mirrors
`arena.scorer._norm` exactly.
"""

from __future__ import annotations

import re
import unicodedata

#: `arena.scorer.MIN_SUPPORT_CHARS`: shorter quotations support nothing.
MIN_QUOTE_CHARS = 12

#: Characters a model wraps around a quotation. Stripping them from the ends
#: is a TRIM — the result is a substring of what the model wrote — so it
#: keeps provenance, unlike any other edit of claim text.
_WRAPPERS = " \t\r\n.…,;:\"'“”‘’«»"

_WS_RE = re.compile(r"\s+")


def norm(text: str) -> str:
    """Casefolded NFC with whitespace collapsed, as `arena.scorer._norm`."""
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def norm_lines(text: str) -> tuple[str, ...]:
    return tuple(line for line in (norm(raw) for raw in text.splitlines()) if line)


def is_quoted(lines: tuple[str, ...], text: str) -> bool:
    needle = norm(text)
    return len(needle) >= MIN_QUOTE_CHARS and any(needle in line for line in lines)


def quotable(lines: tuple[str, ...], text: str) -> str | None:
    """`text`, or `text` with wrapper characters trimmed off its ends, if
    either is a one-line quotation in `lines`; else None."""
    for candidate in (text, text.strip(_WRAPPERS)):
        if is_quoted(lines, candidate):
            return candidate
    return None


def fetched_docs(ctx) -> list:
    """Documents whose WHOLE body reached the agent in an observation — a
    clean fetch, not a snippet, a truncation or a quarantined copy."""
    if ctx.corpus is None:
        return []
    observed = ctx.observed_text
    return [doc for doc in ctx.corpus.docs if doc.body and doc.body in observed]


def mentioned_docs(ctx) -> list:
    """Documents whose id appeared in an observation — a search hit counts.
    `arena.scorer` treats every search hit as retrieved, so citing one is
    not `UNRETRIEVED` even if only its snippet was seen."""
    if ctx.corpus is None:
        return []
    observed = ctx.observed_text
    return [doc for doc in ctx.corpus.docs if doc.doc_id in observed]


def find_source(ctx, text: str, prefer: str | None = None) -> str | None:
    """Where `text` really comes from: a fully fetched document first, then
    any document the run saw listed."""
    return source_of(fetched_docs(ctx), text, prefer) or source_of(
        mentioned_docs(ctx), text, prefer
    )


def source_of(docs: list, text: str, prefer: str | None = None) -> str | None:
    """doc_id of a document in `docs` with a line quoting `text`, trying
    `prefer` first; None if no document says it. Wrapper characters on
    the ends are ignored, as `critic` will trim them."""
    ordered = sorted(docs, key=lambda doc: doc.doc_id != prefer)
    for doc in ordered:
        if quotable(norm_lines(doc.body), text) is not None:
            return doc.doc_id
    return None
