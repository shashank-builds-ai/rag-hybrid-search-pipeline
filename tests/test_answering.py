import json

from rag_hybrid.answering import ExtractiveAnswerer, LLMAnswerer
from rag_hybrid.citations import verify_citations
from rag_hybrid.models import Chunk, Citation, ScoredChunk

CHUNK = Chunk(
    chunk_id="chunk-1",
    source="data-retention.md",
    text="Audit logs are retained for 400 days. Backups are kept for 35 days.",
    heading_path=("Data Retention", "Audit logs"),
)
RETRIEVED = [ScoredChunk(CHUNK, 0.9)]


def test_extractive_answer_quotes_verbatim_with_citation():
    answer = ExtractiveAnswerer().answer("How long are audit logs retained?", RETRIEVED)
    assert not answer.refused
    assert "400 days" in answer.text
    assert answer.citations[0].quote == "Audit logs are retained for 400 days."
    assert all(c.valid for c in verify_citations(answer.citations, [CHUNK]))


def test_extractive_answer_refuses_unsupported_question():
    answer = ExtractiveAnswerer().answer(
        "What is the parental leave allowance for adoptive parents?", RETRIEVED
    )
    assert answer.refused
    assert answer.citations == ()
    assert "threshold" in answer.reason


def test_extractive_answer_refuses_when_nothing_retrieved():
    answer = ExtractiveAnswerer().answer("audit logs", [])
    assert answer.refused and "nothing" in answer.reason


def test_citation_verification_catches_each_failure_mode():
    good = Citation("chunk-1", "data-retention.md", "Audit logs are retained for 400 days.")
    paraphrased = Citation("chunk-1", "data-retention.md", "Logs stay around for ages.")
    unretrieved = Citation("chunk-999", "data-retention.md", "Audit logs are retained for 400 days.")
    wrong_source = Citation("chunk-1", "procurement.md", "Audit logs are retained for 400 days.")
    empty = Citation("chunk-1", "data-retention.md", "  ")
    checks = verify_citations([good, paraphrased, unretrieved, wrong_source, empty], [CHUNK])
    assert [c.valid for c in checks] == [True, False, False, False, False]
    assert "verbatim" in checks[1].problem
    assert "not in the retrieved set" in checks[2].problem
    assert "source mismatch" in checks[3].problem


def test_citation_verification_tolerates_whitespace_differences():
    citation = Citation("chunk-1", "data-retention.md", "Audit logs are\n  retained for 400 days.")
    assert verify_citations([citation], [CHUNK])[0].valid


class FakeChat:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.payload if isinstance(self.payload, str) else json.dumps(self.payload)


def test_llm_answer_accepted_when_citations_verify():
    client = FakeChat(
        {
            "answer": "Audit logs are kept for 400 days.",
            "citations": [
                {"chunk_id": "chunk-1", "quote": "Audit logs are retained for 400 days."}
            ],
        }
    )
    answer = LLMAnswerer(client).answer("How long are audit logs retained?", RETRIEVED)
    assert not answer.refused
    # Source is taken from the chunk, never trusted from the model.
    assert answer.citations[0].source == "data-retention.md"
    assert "chunk-1" in client.calls[0][1]


def test_llm_answer_refused_when_quote_is_invented():
    client = FakeChat(
        {
            "answer": "Audit logs are kept forever.",
            "citations": [{"chunk_id": "chunk-1", "quote": "Audit logs are kept forever."}],
        }
    )
    answer = LLMAnswerer(client).answer("How long are audit logs retained?", RETRIEVED)
    assert answer.refused
    assert "citation verification" in answer.reason


def test_llm_answer_refused_on_bad_json_and_empty_answer():
    assert LLMAnswerer(FakeChat("not json")).answer("q?", RETRIEVED).refused
    empty = FakeChat({"answer": "", "citations": []})
    assert LLMAnswerer(empty).answer("q?", RETRIEVED).refused
    assert LLMAnswerer(empty).answer("q?", []).refused
