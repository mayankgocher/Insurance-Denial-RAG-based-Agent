"""
Build the Chroma index from corpus/ (CLAUDE.md §7 "Ingestion").

    python -m scripts.build_index

1. Parse every corpus file and split it into sections (app/retrieval/parse_*.py).
2. Chunk inside sections (app/retrieval/chunker.py).
3. Embed with the embedding model and store in Chroma at CHROMA_DIR,
   collection `policies`; the CARC descriptions go to collection `codes`.
4. Print the statistics the reviewer needs, then re-read the stored index
   and check it (counts, payer metadata, Aetna Background/References absent).

Rebuilding replaces both collections.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter

from app.core.config import get_settings
from app.retrieval.chunker import code_chunks
from app.retrieval.documents import doc_meta
from app.retrieval.index import CODES, POLICIES, all_metadata, build_index, flatten, open_client, parse_corpus
from app.retrieval.models import SentenceTransformerEmbedder


def words_summary(values) -> str:
    return f"{min(values)}/{statistics.median(values):.0f}/{max(values)}"


def main() -> None:
    s = get_settings()
    t0 = time.time()
    parsed = parse_corpus(s.corpus_dir)
    print(f"Parsed {len(parsed)} files from {s.corpus_dir} in {time.time() - t0:.1f} s\n")

    header = f"{'file':38} {'title':58} {'heads':>5} {'sects':>5} {'chunks':>6} {'words min/med/max':>18} {'tiny':>4} {'hdr/ftr':>7} {'folded':>6}"
    print(header)
    print("-" * len(header))
    for doc, chunks, tiny in parsed:
        w = [c.body_words for c in chunks]
        print(f"{doc.meta.source_file:38} {doc.title[:58]:58} {doc.headings_detected:>5} {len(doc.sections):>5} "
              f"{len(chunks):>6} {words_summary(w):>18} {tiny:>4} {doc.furniture_lines_removed:>7} "
              f"{doc.labels_folded:>6}")
    print("\nColumns: heads = headings detected; sects = sections with text; tiny = chunks under 5 words dropped;")
    print("hdr/ftr = repeated PDF header/footer lines removed; folded = PDF 'headings' under 30 words kept as inline labels.")

    print("\nSections dropped (with everything under them):")
    for doc, _, _ in parsed:
        if doc.dropped_sections:
            counts = Counter(doc.dropped_sections)
            shown = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in counts.items())
            print(f"  {doc.meta.source_file}: {shown}")

    zero = [doc.meta.source_file for doc, _, _ in parsed if doc.headings_detected == 0]
    print(f"\nFiles with zero detected headings (cited by page only): {zero or 'none'}")

    chunks = flatten(parsed)
    codes = code_chunks()
    w = [c.body_words for c in chunks]
    buckets = Counter(min(x // 100, 4) for x in w)
    print(f"\nAll policy chunks: {len(chunks)}; words per chunk min/median/max {words_summary(w)}")
    print("  by size: " + ", ".join(f"{b * 100}-{b * 100 + 99}: {buckets[b]}" if b < 4 else f"400+: {buckets[b]}"
                                    for b in range(5)))
    by_type = Counter((c.metadata["payer"], c.metadata["doc_type"]) for c in chunks)
    print("  by payer/doc_type: " + ", ".join(f"{p}/{d} {n}" for (p, d), n in sorted(by_type.items())))
    print(f"CARC code chunks: {len(codes)}")

    print(f"\nLoading embedding model {s.embedding_model} (CPU)")
    t1 = time.time()
    embedder = SentenceTransformerEmbedder(s.embedding_model)
    print(f"  loaded in {time.time() - t1:.1f} s")
    client = open_client(s.chroma_dir)
    t2 = time.time()
    counts = build_index(client, chunks, codes, embedder)
    print(f"Embedded and stored {counts} in {time.time() - t2:.1f} s at {s.chroma_dir}")

    # ── checks on what was actually stored ──
    print("\nChecks on the stored index:")
    stored = all_metadata(client, POLICIES)
    ok_count = len(stored) == len(chunks)
    print(f"  policies count {len(stored)} == chunks {len(chunks)}: {'OK' if ok_count else 'FAIL'}")
    wrong_payer = [m["chunk_id"] for m in stored if m["payer"] != doc_meta(m["source_file"]).payer.value]
    print(f"  every chunk's payer matches its file's payer: {'OK' if not wrong_payer else f'FAIL {wrong_payer[:5]}'}")
    aetna_bad = [m["chunk_id"] for m in stored if m["source_file"].startswith("aetna__coverage")
                 and m["section"].split(" > ")[0] in ("Background", "References")]
    print(f"  Aetna coverage chunks under Background/References: {len(aetna_bad)} "
          f"({'OK' if not aetna_bad else 'FAIL'})")
    aetna_tops = Counter(m["section"].split(" > ")[0] for m in stored if m["source_file"].startswith("aetna__coverage"))
    print(f"  Aetna coverage top-level sections indexed: {dict(aetna_tops)}")
    refs = [m["chunk_id"] for m in stored if any(p.lower().startswith(("reference", "bibliography"))
                                                 for p in m["section"].split(" > "))]
    print(f"  chunks under any References/Bibliography heading: {len(refs)} ({'OK' if not refs else 'FAIL'})")
    code_meta = all_metadata(client, CODES)
    print(f"  codes count {len(code_meta)}, all payer=ALL/doc_type=code_reference: "
          f"{'OK' if all(m['payer'] == 'ALL' and m['doc_type'] == 'code_reference' for m in code_meta) else 'FAIL'}")
    print(f"\nTotal time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
