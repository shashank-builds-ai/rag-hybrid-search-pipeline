"""Command line: ingest a folder, ask questions, evaluate, serve."""

from __future__ import annotations

import argparse
import sys

from .answering import ExtractiveAnswerer
from .chunking import chunk_documents
from .evaluation import evaluate, load_questions
from .filters import SearchFilters
from .ingestion import load_documents
from .retrieval import HybridRetriever
from .store import load_chunks, save_chunks


def _add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", action="append", default=[],
        help="only search sources matching this glob (repeatable)",
    )
    parser.add_argument(
        "--exclude-source", action="append", default=[],
        help="never search sources matching this glob (repeatable; wins over --source)",
    )
    parser.add_argument(
        "--heading", default=None,
        help="only search chunks whose heading path contains this text",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-hybrid", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="chunk a folder of .md/.txt files into an index")
    ingest.add_argument("folder")
    ingest.add_argument("--index", default="index.json")
    ingest.add_argument("--max-chars", type=int, default=900)
    ingest.add_argument("--overlap", type=int, default=150)

    query = sub.add_parser("query", help="ask a question and print a cited answer")
    query.add_argument("question")
    query.add_argument("--index", default="index.json")
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument(
        "--mmr-lambda",
        type=float,
        default=None,
        help="diversify results with MMR at this lambda in [0, 1] (1 = pure relevance)",
    )
    _add_filter_args(query)

    search = sub.add_parser("search", help="show ranked chunks with component scores")
    search.add_argument("question")
    search.add_argument("--index", default="index.json")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument(
        "--mmr-lambda",
        type=float,
        default=None,
        help="diversify results with MMR at this lambda in [0, 1] (1 = pure relevance)",
    )
    _add_filter_args(search)

    evaluation = sub.add_parser("eval", help="recall@k and MRR on a labelled question set")
    evaluation.add_argument("--corpus", default="sample_corpus")
    evaluation.add_argument("--questions", default="eval/questions.json")
    evaluation.add_argument("--k", type=int, default=5)

    serve = sub.add_parser("serve", help="run the FastAPI service")
    serve.add_argument("--index", default="index.json")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "ingest":
            documents = load_documents(args.folder)
            chunks = chunk_documents(
                documents, max_chars=args.max_chars, overlap=args.overlap
            )
            save_chunks(chunks, args.index)
            print(
                f"Ingested {len(documents)} documents into {len(chunks)} chunks "
                f"-> {args.index}"
            )
            return 0

        if args.command in {"query", "search"}:
            retriever = HybridRetriever(load_chunks(args.index), mmr_lambda=args.mmr_lambda)
            filters = SearchFilters(
                sources=tuple(args.source),
                exclude_sources=tuple(args.exclude_source),
                heading_contains=args.heading,
            )
            results = retriever.search(args.question, top_k=args.top_k, filters=filters)
            if args.command == "search":
                for rank, result in enumerate(results, start=1):
                    heading = " > ".join(result.chunk.heading_path) or "(no heading)"
                    components = ", ".join(
                        f"{k}={v:.3f}" for k, v in sorted(result.component_scores.items())
                    )
                    print(f"{rank}. {result.chunk.source} :: {heading}")
                    print(f"   score={result.score:.3f} ({components})")
                    print(f"   {' '.join(result.chunk.text.split())[:160]}...")
                if not results:
                    print("No matching chunks.")
                return 0
            answer = ExtractiveAnswerer().answer(args.question, results)
            print(answer.text)
            if answer.refused:
                print(f"Refused: {answer.reason}")
                return 0
            print("\nCitations:")
            for i, citation in enumerate(answer.citations, start=1):
                heading = " > ".join(citation.heading_path) or "(no heading)"
                print(f'[{i}] {citation.source} :: {heading} ({citation.chunk_id})')
                print(f'    "{citation.quote}"')
            return 0

        if args.command == "eval":
            documents = load_documents(args.corpus)
            chunks = chunk_documents(documents)
            report = evaluate(
                HybridRetriever(chunks), load_questions(args.questions), k=args.k
            )
            print(
                f"Corpus: {len(documents)} documents, {len(chunks)} chunks | "
                f"questions: {report.questions} | k={report.k}"
            )
            print(f"recall@{report.k}: {report.mean_recall_at_k:.3f}")
            print(f"MRR: {report.mrr:.3f}")
            for result in report.results:
                print(
                    f"- recall={result.recall_at_k:.2f} rr={result.reciprocal_rank:.2f} "
                    f"{result.question}"
                )
            return 0

        if args.command == "serve":
            import uvicorn

            from .api import create_app

            uvicorn.run(
                create_app(load_chunks(args.index)), host=args.host, port=args.port
            )
            return 0
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2  # pragma: no cover - argparse enforces the command set


if __name__ == "__main__":
    raise SystemExit(main())
