"""
Evidence for an open question in PROGRESS.md (stage 3): for a Medicare
late-filing denial, the routed task `cms_manual: FILING_GOOD_CAUSE` keeps
three Chapter 29 passages about the deadline for filing *appeals*, while the
claim filing limit (Chapter 1, section 70) ranks lower and misses the quota.

This script prints, for the same claim, the routed task and - for
comparison only - the FILING template run on cms_manual. It changes nothing
in the routing table.

    python -m scripts.probe_medicare_filing
"""

from __future__ import annotations

from app.core.config import get_settings
from app.core.enums import DenialCategory, DocType, Payer
from app.core.routing import QueryTemplate, RetrievalTask
from app.retrieval.index import open_client
from app.retrieval.models import CrossEncoderReranker, SentenceTransformerEmbedder
from app.retrieval.search import RetrievalRequest, Retriever


def main() -> None:
    s = get_settings()
    r = Retriever(open_client(s.chroma_dir), SentenceTransformerEmbedder(s.embedding_model),
                  CrossEncoderReranker(s.reranker_model))
    req = RetrievalRequest(DenialCategory.TIMELY_FILING, Payer.MEDICARE, cpt="97140", diagnosis="M16.11", carc="29")
    for label, task in [("ROUTED (CLAUDE.md §6.6)", RetrievalTask(DocType.CMS_MANUAL, QueryTemplate.FILING_GOOD_CAUSE)),
                        ("COMPARISON ONLY, not routed", RetrievalTask(DocType.CMS_MANUAL, QueryTemplate.FILING))]:
        t = r.run_task(task, req)
        print(f"\n== {label}: cms_manual / {task.template.value}")
        print(f"   query: {t.query}")
        for rank, c in enumerate(t.candidates[:12], start=1):
            kept = "KEPT " if c in t.kept else "     "
            print(f"   {rank:2}. {kept} {c.rerank_score:+6.2f}  {c.chunk_id:32} p.{c.metadata.get('page')}  "
                  f"{c.metadata['section'].split(' > ')[-1][:80]}")


if __name__ == "__main__":
    main()
