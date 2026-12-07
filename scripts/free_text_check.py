"""
Run only the free-text denial reasons of scripts/llm_smoke.py through the
free-text path (CLAUDE.md §10.4) against the real model in `.env`:

    python -m scripts.free_text_check --out logs/stage-4-free-text-fix.txt

For each reason: the dense-only top 5 (the stage 4 behaviour, for
comparison), the hybrid top 5 that the model is offered now (dense + BM25,
RRF), the rank of the expected code in each, the LLM call as sent, and the
code it chose. The API key is never printed; the script checks the log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.core.config import get_settings
from app.llm.client import LLM, OpenAICompatibleClient
from app.llm.free_text import map_free_text
from app.retrieval.index import open_client
from app.retrieval.models import SentenceTransformerEmbedder
from app.retrieval.search import POOL, Retriever
from scripts.llm_smoke import FREE_TEXT, log_call

EXPECTED = {FREE_TEXT[0]: "29", FREE_TEXT[1]: "197", FREE_TEXT[2]: "18"}   # for the reader only


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/stage-4-free-text-fix.txt")
    args = parser.parse_args()
    s = get_settings()
    out_path = Path(args.out)
    with out_path.open("w", encoding="utf-8") as fh:
        def emit(text: str = "") -> None:
            fh.write(text + "\n")
            fh.flush()

        llm = LLM(OpenAICompatibleClient(s), on_record=lambda r: log_call(emit, r))
        retriever = Retriever(open_client(s.chroma_dir), SentenceTransformerEmbedder(s.embedding_model),
                              reranker=None)
        codes = retriever._codes_subset()[0]
        emit(f"Free-text path: codes search (dense + BM25, RRF) -> model picks a candidate. Model {s.llm_model}.")
        results = []
        for text in FREE_TEXT:
            want = EXPECTED[text]
            dense = [m["carc_code"] for m in codes.query(query_embeddings=[retriever.embedder.embed_query(text)],
                                                         n_results=POOL, include=["metadatas"])["metadatas"][0]]
            hybrid = [c for c, _, _ in retriever.search_codes(text, k=POOL)]
            cands = retriever.search_codes(text, k=5)

            def rank(order):
                return order.index(want) + 1 if want in order else f"not in top {POOL}"

            emit("\n" + "=" * 100 + f"\ntext: {text}\nexpected code (reader only): {want}\n" + "=" * 100)
            emit(f"rank of {want}: dense only {rank(dense)}; hybrid {rank(hybrid)}")
            emit(f"dense-only top 5 (stage 4): {', '.join(dense[:5])}")
            emit("hybrid top 5 (offered to the model now):")
            for code, desc, score in cands:
                emit(f"   {code:5} rrf {score:.4f}  {desc}")
            mapping = map_free_text(llm, text, cands)
            emit(f"\n  chosen: {mapping.code or 'none'} -> category {mapping.category.value} ({mapping.status}); "
                 f"{mapping.reason}")
            results.append((text, want, mapping.code, mapping.category.value, mapping.status))

        emit("\n" + "=" * 100 + "\nSUMMARY\n" + "=" * 100)
        for text, want, code, cat, status in results:
            emit(f"{text!r} -> {code or 'none'} ({cat}, {status}); expected {want}")

    key = s.llm_api_key
    leaked = bool(key) and key in out_path.read_text(encoding="utf-8")
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\nAPI key check: the key is {'PRESENT - DO NOT COMMIT' if leaked else 'not present'} in this log.\n")
    print(f"wrote {out_path}; API key in log: {leaked}")
    sys.exit(1 if leaked else 0)


if __name__ == "__main__":
    main()
