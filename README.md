# RAG Pipeline with Hybrid Search

A retrieval-augmented generation pipeline over internal documents where every
answer is checked against its evidence before it is returned. BM25 and dense
retrieval run side by side, their rankings are fused and reranked, and an
answer whose citations do not verify verbatim against the retrieved chunks is
refused instead of shipped.

It runs end to end with **no API key and no model download**: the defaults are
a local hashing embedder and an extractive answerer. External embedding and
chat providers are optional adapters behind environment variables.

The sample corpus in `sample_corpus/` is original, fictional demo data — an
internal handbook for an invented company — written for this project.

## Architecture

```mermaid
flowchart LR
    A[".md / .txt folder"] --> B["Heading-aware chunking<br/>overlap + stable IDs"]
    B --> C[("JSON index")]
    C --> D["BM25<br/>(from scratch)"]
    C --> E["Dense vectors<br/>local hashing, or external adapter"]
    Q["Question"] --> D
    Q --> E
    D --> F["Reciprocal-rank fusion"]
    E --> F
    F --> G["Lexical reranker<br/>coverage, headings, phrase"]
    G --> H["Answerer<br/>extractive default, LLM optional"]
    H --> I{"Citations verify<br/>verbatim?"}
    I -->|yes| J["Answer + citations"]
    I -->|no| K["Refusal with reason"]
```

## Quickstart

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
rag-hybrid ingest sample_corpus --index index.json
rag-hybrid query "How long are audit logs retained?" --index index.json
```

Output:

```text
Ingested 8 documents into 29 chunks -> index.json
Audit logs recording who accessed or changed customer data are retained for 400 days in append-only storage. [1] Every production session is recorded in the audit logs. [2]

Citations:
[1] data-retention.md :: Data Retention > Audit logs (chunk-edb38498b627db31)
    "Audit logs recording who accessed or changed customer data are retained for 400 days in append-only storage."
[2] security-access.md :: Security and Access > Production access (chunk-81b47b5c5b39ac1e)
    "Every production session is recorded in the audit logs."
```

A question the corpus cannot support is refused, with the reason:

```bash
rag-hybrid query "What is the parental leave allowance?" --index index.json
```

```text
I could not find support for an answer in the indexed documents.
Refused: best retrieved sentence covers 0% of the question terms, below the 30% threshold
```

Inspect ranking instead of an answer — every component score is shown (output abbreviated to the top result):

```bash
rag-hybrid search "audit logs retained" --index index.json --top-k 2
```

```text
1. data-retention.md :: Data Retention > Audit logs
   score=0.867 (bm25=11.745, coverage=1.000, dense=0.442, exact_phrase=0.000, heading_match=0.667, reranked=0.867, rrf=0.033)
```

Run the tests and the evaluation:

```bash
pytest
rag-hybrid eval --corpus sample_corpus --questions eval/questions.json --k 5
```

## API

```bash
rag-hybrid serve --index index.json --port 8765
curl -s -X POST localhost:8765/answer \
  -H 'Content-Type: application/json' \
  -d '{"query": "How long are audit logs retained?", "top_k": 3}'
```

```json
{"query": "How long are audit logs retained?",
 "answer": "Audit logs recording who accessed or changed customer data are retained for 400 days in append-only storage. [1] Every production session is recorded in the audit logs. [2]",
 "refused": false, "reason": "",
 "citations": [{"chunk_id": "chunk-edb38498b627db31", "source": "data-retention.md",
                "heading_path": ["Data Retention", "Audit logs"],
                "quote": "Audit logs recording who accessed or changed customer data are retained for 400 days in append-only storage."},
               {"chunk_id": "chunk-81b47b5c5b39ac1e", "source": "security-access.md",
                "heading_path": ["Security and Access", "Production access"],
                "quote": "Every production session is recorded in the audit logs."}]}
```

Endpoints: `GET /health`, `GET /stats`, `POST /documents` (re-posting a source
replaces its chunks), `POST /search`, `POST /answer`. Querying an empty index
returns `409`, not an empty answer.

Docker (builds the sample index into the image; no key needed):

```bash
docker build -t rag-hybrid .
docker run --rm -p 8000:8000 rag-hybrid
```

## How it works

| Stage | Default (offline) | Optional |
|---|---|---|
| Ingestion | `.md`, `.markdown`, `.txt`, recursive, UTF-8 | — |
| Chunking | Markdown-heading sections first, then 900-char windows with 150-char overlap; IDs hash source + heading path + position + text | `--max-chars`, `--overlap` |
| Sparse | Okapi BM25 written from scratch (`k1=1.5`, `b=0.75`, `log(1+…)` IDF) | — |
| Dense | Signed feature hashing of unigrams + bigrams, 512 dims, sublinear TF, cosine | `ExternalEmbedder` (OpenAI-style `/embeddings`, env-keyed) |
| Fusion | Reciprocal-rank fusion, `k=60` | per-retriever weights |
| Reranking | Own lexical reranker: fused rank, query coverage, heading match, exact phrase | MMR diversification (`mmr_lambda` / `--mmr-lambda`) |
| Filtering | — | `SearchFilters`: source globs (include/exclude) + heading substring, applied before the top-k cut |
| Answering | Extractive: best verbatim sentences, one per chunk, coverage threshold | `LLMAnswerer` (env-keyed chat model, JSON + citations) |
| Storage | Plain JSON chunk file; indexes rebuilt on load | — |

**Citation verification is the point of the project.** A citation passes only
if the chunk was actually retrieved, the quote appears verbatim in that chunk
(whitespace aside), and the source matches the chunk's real source. The LLM
path goes through the same gate as the extractive path, and the source name is
always taken from the chunk, never from the model. Invented quotes, paraphrases
presented as quotes, and unretrieved chunk IDs all produce a refusal — each
case has a test.

### Diversifying with MMR

When the head of the list is near-duplicates of one passage, an optional
maximal-marginal-relevance stage re-picks the top-k greedily, maximising
`lambda * relevance - (1 - lambda) * max_similarity_to_already_picked`
(similarity is cosine in the same embedding space the dense index uses).
`lambda=1` is pure relevance, `lambda=0` pure diversity after the first
pick; 0.5-0.7 is the useful middle. It is off by default, so existing
rankings and the evaluation below are unchanged.

```python
from rag_hybrid import HybridRetriever, mmr_rerank

retriever = HybridRetriever(chunks, mmr_lambda=0.6)
results = retriever.search("trial retention offers", top_k=5)
# or diversify any scored list directly:
results = mmr_rerank(candidates, lambda_=0.6, top_k=5)
```

```bash
rag-hybrid search "trial retention offers" --mmr-lambda 0.6
```

Each result keeps its explanation: `component_scores` gains `mmr`,
`mmr_relevance`, `mmr_max_similarity`, and `pre_mmr_score`.

### Restricting search with metadata filters

A question about the security handbook should not be answered from
travel expenses, however well the words match. `SearchFilters`
restricts retrieval by source glob (include and exclude; exclude
wins) and by heading-path substring (case-insensitive), composing
with AND. Filters apply *before* the top-k cut — the candidate pool
widens to the whole index while a filter is active, so filtered-out
chunks cannot starve the result list below `top_k` when matching
chunks exist further down the ranking. The cost is reranking the
full fused list, paid only when filtering.

```python
from rag_hybrid import HybridRetriever, SearchFilters, chunk_documents, load_documents

retriever = HybridRetriever(chunk_documents(load_documents("sample_corpus")))
results = retriever.search(
    "audit logs retained", top_k=3,
    filters=SearchFilters(sources="data-*.md"),   # bare string = one glob
)
print([(r.chunk.source, r.chunk.heading_path) for r in results])
# [('data-retention.md', ('Data Retention', 'Audit logs')),
#  ('data-retention.md', ('Data Retention', 'Backups'))]

filters = SearchFilters(heading_contains="audit logs",
                        exclude_sources="security-*.md")
```

Same filters on the CLI (`--source` / `--exclude-source` repeatable,
`--heading`) for both `search` and `query`, and in the API as
`sources` / `exclude_sources` / `heading_contains` fields on
`/search` and `/answer` (blank patterns are a `422`, never a silent
match-all):

```bash
rag-hybrid search "audit logs retained" --index index.json --source 'data-*.md' --top-k 2
rag-hybrid query "How long are audit logs retained?" --index index.json --heading "audit logs"
```

## Measured evaluation

Run on the included original sample corpus only — 8 documents, 29 chunks,
24 original labelled questions in `eval/questions.json` (including paraphrases
such as *"Can engineers ship code on a Friday?"*), relevant sources labelled by
hand:

```text
Corpus: 8 documents, 29 chunks | questions: 24 | k=5
recall@5: 1.000
MRR: 0.951
```

Read that honestly: 29 chunks is small enough that recall@5 saturates, so this
is a regression harness and a sanity check, not a benchmark. MRR below 1.0
comes from two paraphrase questions whose best source ranked second and third.
The harness labels relevant *sources*, not chunk IDs, so the question set
survives chunking changes.

Test suite: 72 tests, all offline. External adapters are tested through a fake
in-process transport; no test touches the network or a real key.

## Design decisions and trade-offs

- **Rank fusion, not score blending.** BM25 scores and cosine similarities are
  not comparable scales; RRF uses ranks only, so neither retriever can drown
  the other when its scores happen to be large.
- **A transparent reranker, not a cross-encoder.** A cross-encoder would rank
  better but needs a model download and cannot explain itself. Here every
  weight is in the constructor and every component score is returned by
  `/search`, so a surprising ranking is debuggable.
- **Hashing vectors, honestly labelled.** The offline embedder captures lexical
  overlap and word order, not semantics — "car" and "automobile" are unrelated
  to it. That is the price of zero-setup; the external adapter is the semantic
  route, and it plugs into the same index.
- **No vector database.** Brute-force cosine is exact and fine at this scale. A
  vector DB earns its place when a corpus outgrows memory or needs concurrent
  writers; adding one here would be a logo, not engineering.
- **Extractive by default.** Verbatim sentences cannot hallucinate wording, and
  the refusal threshold is a measurable coverage number. The cost is answers
  that read like quotations, because they are.
- **JSON index, rebuilt on load.** Inspectable, and impossible to desynchronise
  from the text it represents. The rebuild cost only matters far beyond the
  corpus size this targets.
- **Loud ingestion failures.** A non-UTF-8 file raises instead of being skipped;
  a corpus that quietly loses a document is worse than a crash.

## Failure handling

Missing corpus folder or index file, unsupported index version, invalid
chunking parameters, and unlabelled eval questions raise clear errors (CLI exit
code 2). Empty queries retrieve nothing. Dense search floors tiny positive
scores so hashing collisions do not enter the candidate pool. Provider adapters
raise `ProviderError` for a missing key, a network failure, or an unexpected
response shape. A model that returns malformed JSON, an empty answer, or
unverifiable citations gets a refusal, not a best effort.

## Limitations

- Markdown and plain text only — no PDF, HTML, or tables-with-structure parsing.
- No stemming or synonym handling in the offline path, so paraphrases that share
  no vocabulary with the source can miss.
- Extractive answers select sentences by query-term coverage; they do not
  synthesise across documents or answer multi-hop questions.
- One in-memory index per API process, rebuilt on every `POST /documents`; no
  auth, no persistence of API-posted documents, no concurrent-writer safety.
- Sentence splitting is punctuation-based and will mishandle abbreviations.
- The evaluation corpus is small (see above); retrieval quality on a large,
  messy corpus is unmeasured.

## Extending

- **Real semantic vectors:** set `RAG_EMBEDDING_API_KEY` / `RAG_EMBEDDING_MODEL`
  (see `.env.example`) and pass `ExternalEmbedder()` to `HybridRetriever` — any
  object with `embed(texts) -> list[list[float]]` works.
- **Generated answers:** `LLMAnswerer(ExternalChatClient())` with
  `RAG_LLM_API_KEY` / `RAG_LLM_MODEL`; citations are still verified.
- **New file types:** add a loader in `ingestion.py` that returns `Document`
  objects; chunking onward is format-agnostic.
- **A stronger reranker:** replace `LexicalReranker` with anything exposing
  `rerank(query, candidates)`.
- **Scale:** swap `DenseIndex`'s brute force for an ANN index and `store.py` for
  a database, keeping the `Chunk` contract.

## Layout

```text
src/rag_hybrid/   ingestion, chunking, bm25, dense, fusion, rerank, filters,
                  retrieval, citations, answering, providers,
                  evaluation, store, api, cli
sample_corpus/    8 original fictional handbook documents
eval/             24 labelled questions
tests/            72 offline tests
```

## License

MIT — see `LICENSE`.
