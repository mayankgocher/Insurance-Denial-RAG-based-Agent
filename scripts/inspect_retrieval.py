"""
Show what retrieval returns for every example case (CLAUDE.md §14 stage 3).

    python -m scripts.inspect_retrieval > logs/stage-3-retrieval.txt

Needs: the seeded database, data/examples.json (scripts/pick_examples.py),
the Chroma index (scripts/build_index.py) and the two cached models.

For each example: the claim facts retrieval uses, then per routing task the
filter, the queries, and the top candidates after reranking with their
source file, section, page, scores and the first ~200 characters. Kept
chunks are marked with their [S#] id; the rest say why they were not kept
(below the score threshold, or over the 3-per-task quota). At the end:
a payer cross-check over every candidate, and the reranker score spread
(input for tuning the threshold later).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import List

from app.core.carc import get_carc
from app.core.claim_builder import BuildSpec, build_claim
from app.core.config import get_settings
from app.core.procedures import diagnosis_text, family_for_cpt, procedure_text
from app.db import queries
from app.db.extract import claim_row, orm_to_row
from app.db.session import make_engine, make_session_factory
from app.retrieval.index import open_client
from app.retrieval.models import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.search import MIN_RERANK_SCORE, PER_TASK, RetrievalRequest, Retriever

SHOW = 5            # candidates printed per task
RULE = "=" * 100


def preview(text: str, n: int = 200) -> str:
    body = text.split("\n\n", 1)[1] if "\n\n" in text else text
    body = " ".join(body.split())
    return body[:n] + ("..." if len(body) > n else "")


async def example_row(session, ex: dict) -> dict:
    if ex["kind"] == "claim":
        return orm_to_row(await queries.get_claim(session, ex["claim_id"]))
    spec = BuildSpec(**ex["build"])
    patient = await queries.load_patient_context(session, spec.patient_id)
    built = build_claim(spec, patient)
    return claim_row(built.edi_835, built.edi_837)


async def main(examples_path: Path) -> None:
    s = get_settings()
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    t = time.time()
    retriever = Retriever(open_client(s.chroma_dir), SentenceTransformerEmbedder(s.embedding_model),
                          CrossEncoderReranker(s.reranker_model))
    print(f"Retrieval inspection: {len(examples)} example cases")
    print(f"Models: {s.embedding_model} (dense), {s.reranker_model} (reranker); loaded in {time.time() - t:.1f} s")
    print(f"Threshold: rerank logit >= {MIN_RERANK_SCORE}; quota {PER_TASK} per task; "
          f"showing the top {SHOW} candidates per task (of up to 20 reranked).")
    print("Markers: [S#] kept and cited as S#; [below] under the threshold; [quota] passed but over the quota.")

    all_scores: List[float] = []
    payer_violations = []
    summary = []
    engine = make_engine()
    try:
        async with make_session_factory(engine)() as session:
            for n, ex in enumerate(examples, start=1):
                row = await example_row(session, ex)
                req = RetrievalRequest.from_row(row)
                carc = get_carc(req.carc or "")
                fam = family_for_cpt(req.cpt or "")
                print(f"\n{RULE}\nEXAMPLE {n}: {ex['id']} — {ex['title']}\n{RULE}")
                source = f"existing claim {row['claim_id']}" if ex["kind"] == "claim" else \
                    f"built claim {row['claim_id']} from {ex['build']}"
                print(f"Source:    {source}")
                print(f"Payer:     {req.payer.value}")
                print(f"CPT:       {req.cpt} — {procedure_text(req.cpt or '')} "
                      f"(family: {fam.value if fam else 'none -> no coverage-policy search'})")
                print(f"Diagnosis: {req.diagnosis or '(none)'} — {diagnosis_text(req.diagnosis or '')}")
                print(f"CARC:      {req.carc} — {carc.description if carc else '(unknown)'}")
                print(f"RARCs:     {', '.join(req.rarcs) or '(none)'}")
                print(f"Category:  {req.category.value} (from the CARC table)")

                t0 = time.time()
                result = retriever.retrieve(req)
                elapsed = time.time() - t0
                kept_total = 0
                for i, task in enumerate(result.tasks, start=1):
                    print(f"\n  Task {i}: {task.task.doc_type.value} / {task.task.template.value} -> status: {task.status}")
                    if task.where is not None:
                        print(f"    filter:  {json.dumps(task.where)}   ({task.subset_size} chunks match)")
                        print(f"    dense query:   {task.query}")
                        print(f"    keyword query: {task.keyword_query}")
                    if task.message:
                        print(f"    note: {task.message}")
                    if task.kept:
                        print(f"    section label: {task.label}")
                    for c in task.candidates:
                        all_scores.append(c.rerank_score)
                        if c.metadata["payer"] not in (req.payer.value, "ALL"):
                            payer_violations.append((ex["id"], c.chunk_id))
                    for rank, c in enumerate(task.candidates[:SHOW], start=1):
                        mark = f"[{c.source_id}]" if c.source_id and c in task.kept else (
                            "[below]" if c.rerank_score < MIN_RERANK_SCORE else "[quota]")
                        m = c.metadata
                        page = f" p.{m['page']}" if "page" in m else ""
                        print(f"    {rank}. {mark:7} rerank {c.rerank_score:+6.2f} | dense #{c.dense_rank or '-'} "
                              f"bm25 #{c.bm25_rank or '-'} | {m['source_file']}{page} | {c.chunk_id}")
                        print(f"       section: {m['section']}")
                        print(f"       text:    {preview(c.text)}")
                    kept_total += len(task.kept)
                summary.append((ex["id"], req.payer.value, req.category.value,
                                " / ".join(f"{t.task.template.value}:{t.status}:{len(t.kept)}" for t in result.tasks),
                                kept_total, elapsed))
                print(f"\n  Retrieval time: {elapsed:.2f} s; chunks handed to the LLM: {kept_total}")
    finally:
        await engine.dispose()

    print(f"\n{RULE}\nSUMMARY\n{RULE}")
    for ex_id, payer, cat, tasks, kept, el in summary:
        print(f"{ex_id:28} {payer:9} {cat:20} kept {kept}  ({el:.2f} s)  {tasks}")
    print(f"\nPayer check over every reranked candidate ({len(all_scores)}): "
          + ("OK, none from another payer" if not payer_violations else f"FAIL {payer_violations}"))
    if all_scores:
        passed = sum(x >= MIN_RERANK_SCORE for x in all_scores)
        q = statistics.quantiles(all_scores, n=4)
        print(f"Reranker scores: min {min(all_scores):+.2f}, quartiles {q[0]:+.2f} / {q[1]:+.2f} / {q[2]:+.2f}, "
              f"max {max(all_scores):+.2f}; {passed} of {len(all_scores)} at or above {MIN_RERANK_SCORE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", default="data/examples.json", type=Path)
    asyncio.run(main(ap.parse_args().examples))
