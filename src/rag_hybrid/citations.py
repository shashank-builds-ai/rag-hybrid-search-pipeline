"""Citation verification: the gate every answer must pass.

A citation is only accepted when all of the following hold:

1. the cited chunk ID is one of the chunks actually retrieved;
2. the quoted text appears verbatim in that chunk (whitespace aside);
3. the claimed source matches the chunk's real source.

Anything else -- a paraphrased "quote", a chunk that was never retrieved,
a borrowed source name -- fails, and the caller refuses the answer rather
than shipping an unsupported claim.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Chunk, Citation
from .tokenize import normalize_whitespace


@dataclass(frozen=True)
class CitationCheck:
    citation: Citation
    valid: bool
    problem: str = ""


def verify_citations(
    citations: list[Citation] | tuple[Citation, ...], retrieved: list[Chunk]
) -> list[CitationCheck]:
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}
    checks: list[CitationCheck] = []
    for citation in citations:
        chunk = by_id.get(citation.chunk_id)
        if chunk is None:
            checks.append(
                CitationCheck(citation, False, "chunk was not in the retrieved set")
            )
        elif citation.source != chunk.source:
            checks.append(
                CitationCheck(
                    citation,
                    False,
                    f"source mismatch: cited {citation.source!r}, chunk is from {chunk.source!r}",
                )
            )
        elif not citation.quote.strip():
            checks.append(CitationCheck(citation, False, "quote is empty"))
        elif normalize_whitespace(citation.quote) not in normalize_whitespace(chunk.text):
            checks.append(
                CitationCheck(citation, False, "quote does not appear verbatim in the chunk")
            )
        else:
            checks.append(CitationCheck(citation, True))
    return checks


def all_valid(checks: list[CitationCheck]) -> bool:
    return bool(checks) and all(check.valid for check in checks)
