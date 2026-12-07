"""
Query side of retrieval (CLAUDE.md §7 "Query (per task)").

For one denial, the routing table (app/core/routing.py) gives a list of
tasks, each `(doc_type, query template)`. Every task runs on its own:

1. Filter first: payer IN (claim payer, ALL), doc_type = task doc_type, and
   for coverage policies with a known procedure family, procedure = family.
   Searching is done only inside that subset, so a chunk from another payer
   can never come back (filtering after the search could, and could also
   leave too few results).
2. Hybrid search inside the subset:
   - dense: the prose query, top 20 by cosine similarity (Chroma);
   - keyword: BM25 over the same subset with the codes (CPT, CARC, RARC)
     plus a few key terms, top 20. Exact codes matter: an embedding sees
     27447 and 27446 as nearly the same, BM25 does not.
     The BM25+ variant is used: plain BM25 (Okapi) gives a term that occurs
     in half of a small subset an IDF of zero (and negative above half), so
     in a 10-chunk coverage policy the exact CPT code could score nothing.
     BM25+'s IDF, log((N+1)/n), stays positive.
   - merged with reciprocal rank fusion (RRF) -> top 20.
3. Rerank those 20 with the cross-encoder against this task's own query.
   Scores from different queries are not comparable, so tasks are never
   merged before this step.
4. Threshold: drop chunks scoring below MIN_RERANK_SCORE (a logit, start
   0.0). If nothing passes, the task is empty and says so. We never pad
   with weak chunks.
5. Quota: keep the top 3 per task.
6. Label each task's chunks as one section for the LLM, with ids S1, S2...
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Plus

from app.core.carc import category_for
from app.core.enums import DenialCategory, DocType, Payer
from app.core.procedures import diagnosis_text, family_for_cpt, procedure_text
from app.core.rarc import split_rarcs
from app.core.routing import QueryTemplate, RetrievalTask, render_query, tasks_for
from app.retrieval.documents import PAYER_DISPLAY
from app.retrieval.index import CODES, POLICIES, get_collection
from app.retrieval.models import Embedder, Reranker

POOL = 20                   # candidates from each of dense and BM25, and after fusion
RRF_K = 60                  # the usual constant from the RRF paper (Cormack et al., 2009)
MIN_RERANK_SCORE = 0.0      # logit; start value from CLAUDE.md §7, to be tuned with an eval set
PER_TASK = 3                # quota of chunks kept per task

# Key terms for the BM25 half, per template. Short, literal words that the
# relevant passages actually use; the prose template is for the dense half.
KEY_TERMS: Dict[QueryTemplate, str] = {
    QueryTemplate.FILING: "timely filing limit deadline days submission",
    QueryTemplate.PRIOR_AUTH: "prior authorization precertification retroactive authorization number",
    QueryTemplate.NECESSITY_CRITERIA: "medically necessary criteria conservative therapy physical therapy weeks months",
    QueryTemplate.APPEAL: "appeal reconsideration redetermination dispute deadline documentation",
    QueryTemplate.CORRECTED_CLAIM: "corrected claim resubmission frequency code replacement missing invalid",
    QueryTemplate.DUPLICATE: "duplicate claim replacement corrected frequency code",
    QueryTemplate.CODING: "modifier coding bundled bundling unbundled edits",
    QueryTemplate.EXCLUSIONS: "excluded exclusions non-covered services not covered",
    QueryTemplate.ELIGIBILITY: "eligibility verification member terminated coverage effective date",
    QueryTemplate.CONTRACT: "fee schedule contracted rates payment dispute reimbursement",
}

# Section labels shown to the LLM, e.g. "CLINICAL CRITERIA (Aetna CPB 0660: Knee Arthroplasty)".
TASK_LABELS: Dict[QueryTemplate, str] = {
    QueryTemplate.FILING: "FILING RULES",
    QueryTemplate.PRIOR_AUTH: "PRIOR AUTHORIZATION",
    QueryTemplate.NECESSITY_CRITERIA: "CLINICAL CRITERIA",
    QueryTemplate.APPEAL: "APPEAL PROCESS",
    QueryTemplate.CORRECTED_CLAIM: "CORRECTED CLAIMS",
    QueryTemplate.DUPLICATE: "DUPLICATE CLAIMS",
    QueryTemplate.CODING: "CODING RULES",
    QueryTemplate.EXCLUSIONS: "EXCLUSIONS",
    QueryTemplate.ELIGIBILITY: "ELIGIBILITY",
    QueryTemplate.CONTRACT: "CONTRACT AND PAYMENT",
}

_STOPWORDS = frozenset("a an and are as at be by for from in is it of on or that the this to was were with".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")      # keeps "m17.11" and "27447" whole


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> Dict[str, float]:
    """Reciprocal rank fusion: score(id) = sum over rankings of 1 / (k + rank), rank from 1."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


# ── request / result types ──────────────────────────────────────────────

@dataclass(frozen=True)
class RetrievalRequest:
    """What retrieval needs to know about one denied claim."""

    category: DenialCategory
    payer: Payer
    cpt: Optional[str] = None
    diagnosis: Optional[str] = None
    carc: Optional[str] = None
    rarcs: Tuple[str, ...] = ()

    @property
    def codes(self) -> List[str]:
        return [c for c in (self.cpt, self.carc, *self.rarcs) if c]

    @classmethod
    def from_row(cls, row: dict) -> "RetrievalRequest":
        """From a flat claim row (app/db/extract.py). The category comes from the CARC table."""
        return cls(category=category_for(row.get("carc") or ""), payer=Payer(row["payer"]), cpt=row.get("cpt"),
                   diagnosis=row.get("principal_diagnosis"), carc=row.get("carc"),
                   rarcs=tuple(split_rarcs(row.get("rarcs"))))


@dataclass
class Candidate:
    chunk_id: str
    text: str
    metadata: dict
    dense_rank: Optional[int]           # 1-based rank in the dense list, None if absent
    bm25_rank: Optional[int]
    rrf_score: float
    rerank_score: Optional[float] = None
    source_id: Optional[str] = None     # "S1"..., set only on kept chunks


@dataclass
class TaskResult:
    task: RetrievalTask
    label: str
    query: str                          # dense / rerank query
    keyword_query: str                  # BM25 query
    where: Optional[dict]               # the Chroma filter, None if the task did not run
    status: str                         # ok | below_threshold | no_documents | no_procedure_family
    message: str = ""
    subset_size: int = 0                # chunks matching the filter
    candidates: List[Candidate] = field(default_factory=list)   # all reranked, best first
    kept: List[Candidate] = field(default_factory=list)


@dataclass
class RetrievalResult:
    request: RetrievalRequest
    tasks: List[TaskResult]

    def sections(self) -> List[Tuple[str, List[Candidate]]]:
        """(label, kept chunks) for tasks that kept something, in routing order."""
        return [(t.label, t.kept) for t in self.tasks if t.kept]

    def messages(self) -> List[str]:
        """Why tasks came back empty, for the explanation ("no specific guidance found ...")."""
        return [t.message for t in self.tasks if t.status == "below_threshold"]

    def format_context(self) -> str:
        """The labeled sections as plain text for the LLM, each chunk with its [S#] id."""
        parts = []
        for label, chunks in self.sections():
            parts.append(f"=== {label} ===")
            for c in chunks:
                where = c.metadata.get("section", "")
                page = f", page {c.metadata['page']}" if "page" in c.metadata else ""
                parts.append(f"[{c.source_id}] ({c.metadata['title']} — {where}{page})\n{c.text}")
        return "\n\n".join(parts)


# ── the retriever ───────────────────────────────────────────────────────

def build_where(payer: Payer, doc_type: DocType, family: Optional[str]) -> dict:
    conditions = [{"payer": {"$in": [Payer(payer).value, Payer.ALL.value]}},
                  {"doc_type": DocType(doc_type).value}]
    if doc_type == DocType.COVERAGE_POLICY and family:
        conditions.append({"procedure": family})
    return {"$and": conditions}


def keyword_query(template: QueryTemplate, codes: Sequence[str]) -> str:
    return " ".join([*codes, KEY_TERMS[template]])


class Retriever:
    def __init__(self, client, embedder: Embedder, reranker: Reranker, *, pool: int = POOL,
                 min_score: float = MIN_RERANK_SCORE, per_task: int = PER_TASK) -> None:
        self.collection = get_collection(client, POLICIES)
        self.client = client
        self.embedder = embedder
        self.reranker = reranker
        self.pool = pool
        self.min_score = min_score
        self.per_task = per_task
        self._subsets: Dict[str, tuple] = {}     # filter -> (ids, texts, metadatas, BM25Plus, token sets)
        self._codes: Optional[tuple] = None      # codes collection + its in-memory BM25 index

    # The filtered subset and its BM25 index, built once per distinct filter.
    def _subset(self, where: dict):
        key = json.dumps(where, sort_keys=True)
        if key not in self._subsets:
            got = self.collection.get(where=where, include=["documents", "metadatas"])
            ids, docs, metas = got["ids"], got["documents"], got["metadatas"]
            tokens = [tokenize(d) for d in docs]
            bm25 = BM25Plus(tokens) if docs else None
            self._subsets[key] = (ids, docs, metas, bm25, [set(t) for t in tokens])
        return self._subsets[key]

    def run_task(self, task: RetrievalTask, request: RetrievalRequest) -> TaskResult:
        family = family_for_cpt(request.cpt or "")
        query = render_query(task.template, procedure_text(request.cpt or ""),
                             diagnosis_text(request.diagnosis or ""))
        kw = keyword_query(task.template, request.codes)
        label = TASK_LABELS[task.template]
        payer_name = PAYER_DISPLAY[Payer(request.payer)]
        result = TaskResult(task=task, label=label, query=query, keyword_query=kw, where=None, status="ok")

        if task.doc_type == DocType.COVERAGE_POLICY and family is None:
            result.status = "no_procedure_family"
            result.message = (f"No coverage policy search: CPT {request.cpt or '(none)'} is not in a procedure "
                              f"family that has coverage policies.")
            return result

        where = build_where(request.payer, task.doc_type, family.value if family else None)
        result.where = where
        ids, docs, metas, bm25, token_sets = self._subset(where)
        result.subset_size = len(ids)
        if not ids:
            result.status = "no_documents"
            result.message = f"No {task.doc_type.value} documents for {payer_name} in the corpus."
            return result

        # Dense half (Chroma searches only inside the filter).
        n = min(self.pool, len(ids))
        dense = self.collection.query(query_embeddings=[self.embedder.embed_query(query)], n_results=n,
                                      where=where, include=[])["ids"][0]
        # Keyword half, over the same subset. Only chunks containing at least one query term
        # are ranked (BM25+ gives every chunk a small floor score, so "> 0" would not filter).
        kw_tokens = tokenize(kw)
        scores = bm25.get_scores(kw_tokens)
        matching = [i for i in range(len(ids)) if token_sets[i].intersection(kw_tokens)]
        keyword = [ids[i] for i in sorted(matching, key=lambda i: (-scores[i], i))[:n]]

        fused = rrf([dense, keyword])
        top = sorted(fused, key=lambda cid: (-fused[cid], cid))[:self.pool]
        position = {cid: i for i, cid in enumerate(ids)}
        dense_rank = {cid: r for r, cid in enumerate(dense, start=1)}
        kw_rank = {cid: r for r, cid in enumerate(keyword, start=1)}
        candidates = [Candidate(cid, docs[position[cid]], metas[position[cid]], dense_rank.get(cid),
                                kw_rank.get(cid), fused[cid]) for cid in top]

        # Rerank against this task's own query.
        for c, s in zip(candidates, self.reranker.score(query, [c.text for c in candidates])):
            c.rerank_score = s
        candidates.sort(key=lambda c: (-c.rerank_score, c.chunk_id))
        result.candidates = candidates
        result.kept = [c for c in candidates if c.rerank_score >= self.min_score][:self.per_task]
        if not result.kept:
            result.status = "below_threshold"
            result.message = f"No specific guidance found in {payer_name}'s documents ({task.doc_type.value})."
        else:
            titles = list(dict.fromkeys(str(c.metadata["title"]) for c in result.kept))
            result.label = f"{label} ({'; '.join(titles)})"
        return result

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        tasks = [self.run_task(t, request) for t in tasks_for(request.category)]
        # Number kept chunks S1, S2, ... across tasks; a chunk kept twice keeps its first id.
        ids: Dict[str, str] = {}
        for t in tasks:
            for c in t.kept:
                c.source_id = ids.setdefault(c.chunk_id, f"S{len(ids) + 1}")
        return RetrievalResult(request, tasks)

    def _codes_subset(self):
        """All CARC chunks with a BM25 index over their texts, built in memory once (407 short texts)."""
        if self._codes is None:
            codes = get_collection(self.client, CODES)
            got = codes.get(include=["documents", "metadatas"])
            tokens = [tokenize(d) for d in got["documents"]]
            self._codes = (codes, got["ids"], got["documents"], got["metadatas"], BM25Plus(tokens),
                           [set(t) for t in tokens])
        return self._codes

    def search_codes(self, text: str, k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Free-text denial reason -> top-k candidate CARC codes (CLAUDE.md §10.4).
        Returns [(code, official description text, RRF score)], best first.

        Hybrid, like the policy search: dense (top POOL) and BM25 over the
        same code texts (top POOL, only codes sharing a word with the text),
        merged with reciprocal rank fusion. No reranker: the model picks
        among the candidates.
        """
        codes, ids, docs, metas, bm25, token_sets = self._codes_subset()
        n = min(self.pool, len(ids))
        dense = codes.query(query_embeddings=[self.embedder.embed_query(text)], n_results=n, include=[])["ids"][0]
        query = tokenize(text)
        scores = bm25.get_scores(query)
        matching = [i for i in range(len(ids)) if token_sets[i].intersection(query)]
        keyword = [ids[i] for i in sorted(matching, key=lambda i: (-scores[i], i))[:n]]
        fused = rrf([dense, keyword])
        position = {cid: i for i, cid in enumerate(ids)}
        top = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
        return [(metas[position[cid]]["carc_code"], docs[position[cid]], fused[cid]) for cid in top]
