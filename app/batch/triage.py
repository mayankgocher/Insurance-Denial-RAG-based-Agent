"""
Batch triage (CLAUDE.md §11): many denials in -> clusters ranked by expected
recovery.

Everything here is code; no LLM call per claim. The only LLM call in a
batch is the manager summary (summary.py), written from the numbers below.

Steps:
  1. Features per claim: payer, CARC, CPT (categorical) and log(amount).
  2. Encode: one-hot for the categoricals, standard scaling for log(amount),
     then multiply each block by its weight (CARC 3.0, payer 2.0, CPT 1.5,
     amount 1.0), so the denial code matters most when grouping.
  3. KMeans for every k from 2 to min(10, n-1); the inertia curve is kept
     for the log; k is chosen at the elbow (`choose_k`).
  4. Each cluster is labelled by its most common payer, CARC and CPT, with
     the share of claims that match (purity).
  5. Expected recovery per claim = amount x recovery rate (§9 statistics,
     the same fallback chain the single-claim analysis uses). Claims with
     no estimate count as 0 and are flagged. Clusters are ranked by the sum.

Why one-hot (the reason this stage exists): the old project label-encoded
payers into integers (Aetna=0, BCBS=1, Cigna=2, UHC=3). KMeans measures
Euclidean distance, so it then treated Aetna as "closer" to BCBS than to
UHC, an ordering that means nothing. With one-hot columns every pair of
different payers is the same distance apart (sqrt(2) x weight), and so is
every pair of different codes.

The weights put the denial code first, so clusters follow denial type and
cost rather than payer (stage 6 live run: logs/stage-6-triage.txt). That is
kept on purpose: a billing team works denials by type. Payer detail is
given per cluster as a payer breakdown (service.payer_breakdown).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.carc import get_carc
from app.core.enums import Payer
from app.core.procedures import procedure_text
from app.retrieval.documents import PAYER_DISPLAY
from app.stats.recovery import RecoveryEstimate, StatsLevel

# Weight of each feature block after encoding (§11). Larger = matters more for the distance.
FEATURE_WEIGHTS: Dict[str, float] = {"carc": 3.0, "payer": 2.0, "cpt": 1.5, "log_amount": 1.0}
K_MIN, K_MAX = 2, 10
KMEANS_SEED = 0
MIN_BATCH = 3            # KMeans with k >= 2 needs at least 3 claims for an elbow
# A label part names a single payer / code only if at least this share of the cluster has it;
# otherwise it says "mixed" (the first live run labelled a 38%-Aetna cluster "Aetna": logs/stage-6-triage-run1.txt).
MIN_LABEL_PURITY = 0.5


@dataclass
class BatchClaim:
    """One denied claim in the batch, with its §9 recovery estimate."""

    claim_id: str
    payer: str
    carc: str
    cpt: str
    amount: float
    estimate: RecoveryEstimate

    @property
    def has_estimate(self) -> bool:
        return self.estimate.level != StatsLevel.NONE

    @property
    def expected_recovery(self) -> float:
        """amount x recovery rate; 0 when there is no estimate (§11)."""
        return self.amount * self.estimate.rate if self.has_estimate else 0.0


@dataclass
class Cluster:
    rank: int
    claims: List[BatchClaim]
    payer: str
    carc: str
    cpt: str
    purity: Dict[str, float]             # share of claims matching the label: payer, carc, cpt, all three

    @property
    def label(self) -> str:
        return cluster_label(self.payer, self.carc, self.cpt, self.purity)

    @property
    def total_amount(self) -> float:
        return sum(c.amount for c in self.claims)

    @property
    def expected_recovery(self) -> float:
        return sum(c.expected_recovery for c in self.claims)

    @property
    def no_estimate(self) -> int:
        return sum(not c.has_estimate for c in self.claims)


@dataclass
class TriageResult:
    claims: List[BatchClaim]
    k: int
    inertia: List[Tuple[int, float]]     # (k, inertia) for every k tried: the elbow curve
    clusters: List[Cluster]              # ranked: highest expected recovery first
    feature_names: List[str] = field(default_factory=list)

    @property
    def total_amount(self) -> float:
        return sum(c.amount for c in self.claims)

    @property
    def expected_recovery(self) -> float:
        return sum(c.expected_recovery for c in self.claims)

    @property
    def no_estimate(self) -> int:
        return sum(not c.has_estimate for c in self.claims)


def cluster_label(payer: str, carc: str, cpt: str, purity: Optional[Dict[str, float]] = None) -> str:
    """
    'Aetna · CARC 50 (medical_necessity) · 27447 total knee replacement (knee arthroplasty)'.

    Each part names the cluster's most common value (§11). When fewer than
    MIN_LABEL_PURITY of the claims share it, the part says "mixed" and gives
    the most common value with its share, so a cluster that is 38% Aetna is
    not presented as an Aetna cluster.
    """
    purity = purity or {}
    try:
        payer_name = PAYER_DISPLAY[Payer(payer)]
    except ValueError:
        payer_name = payer
    entry = get_carc(carc)
    parts = [(payer_name, "payer", "payers"),
             (f"CARC {carc}" + (f" ({entry.category.value})" if entry else ""), "carc", "denial codes"),
             (f"{cpt} {procedure_text(cpt)}", "cpt", "procedures")]
    out = []
    for text, key, plural in parts:
        share = purity.get(key, 1.0)
        out.append(text if share >= MIN_LABEL_PURITY else f"mixed {plural} (most common: {text}, {share:.0%})")
    return " · ".join(out)


# ── features ─────────────────────────────────────────────────────────────

def make_encoder() -> ColumnTransformer:
    """
    One-hot for payer / CARC / CPT, StandardScaler for log(amount), each
    block multiplied by its weight (`transformer_weights`).

    handle_unknown="ignore": a category not seen when fitting becomes an
    all-zero block instead of an error (matters if the encoder is reused).
    """
    return ColumnTransformer(
        [("carc", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["carc"]),
         ("payer", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["payer"]),
         ("cpt", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["cpt"]),
         ("log_amount", StandardScaler(), ["log_amount"])],
        transformer_weights=FEATURE_WEIGHTS,
    )


def claims_frame(claims: Sequence[BatchClaim]) -> pd.DataFrame:
    return pd.DataFrame({"carc": [c.carc for c in claims], "payer": [c.payer for c in claims],
                         "cpt": [c.cpt for c in claims],
                         "log_amount": [math.log1p(max(c.amount, 0.0)) for c in claims]})


def encode(claims: Sequence[BatchClaim]) -> Tuple[np.ndarray, List[str]]:
    encoder = make_encoder()
    X = encoder.fit_transform(claims_frame(claims))
    return np.asarray(X, dtype=float), list(encoder.get_feature_names_out())


# ── choosing k ───────────────────────────────────────────────────────────

def k_range(n_claims: int, n_distinct: int) -> List[int]:
    """k from 2 to min(10, n-1) (§11), and never more clusters than distinct feature rows."""
    return list(range(K_MIN, max(K_MIN, min(K_MAX, n_claims - 1, n_distinct)) + 1))


def choose_k(inertia: Sequence[Tuple[int, float]]) -> int:
    """
    The elbow: the k whose point lies furthest below the straight line from
    the first to the last point of the inertia curve (both axes scaled to
    0-1 first). This is the "kneedle" idea, written out so it can be
    explained: before the elbow inertia falls faster than the line, after
    it slower, so the elbow is where the gap is largest.
    """
    if len(inertia) < 3:
        return inertia[0][0]
    ks = np.array([k for k, _ in inertia], dtype=float)
    ys = np.array([y for _, y in inertia], dtype=float)
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    span = ys[0] - ys[-1]
    y = (ys - ys[-1]) / span if span > 0 else np.zeros_like(ys)
    line = 1.0 - x                       # from (0, 1) to (1, 0)
    gap = line - y                       # how far below the line each point is
    return int(ks[int(np.argmax(gap))])


def elbow(X: np.ndarray, ks: Sequence[int]) -> List[Tuple[int, float]]:
    return [(k, float(KMeans(n_clusters=k, n_init=10, random_state=KMEANS_SEED).fit(X).inertia_)) for k in ks]


# ── labels and ranking ───────────────────────────────────────────────────

def describe_cluster(claims: List[BatchClaim]) -> Tuple[str, str, str, Dict[str, float]]:
    """Most common payer, CARC and CPT (each on its own), and the share of claims that match."""
    payer = Counter(c.payer for c in claims).most_common(1)[0][0]
    carc = Counter(c.carc for c in claims).most_common(1)[0][0]
    cpt = Counter(c.cpt for c in claims).most_common(1)[0][0]
    n = len(claims)
    purity = {"payer": sum(c.payer == payer for c in claims) / n,
              "carc": sum(c.carc == carc for c in claims) / n,
              "cpt": sum(c.cpt == cpt for c in claims) / n,
              "all": sum((c.payer, c.carc, c.cpt) == (payer, carc, cpt) for c in claims) / n}
    return payer, carc, cpt, purity


def rank_clusters(groups: Sequence[List[BatchClaim]]) -> List[Cluster]:
    """Highest expected recovery first; ties by more claims, then by label (deterministic)."""
    clusters = [Cluster(0, g, *describe_cluster(g)) for g in groups if g]
    clusters.sort(key=lambda c: (-c.expected_recovery, -len(c.claims), c.label))
    for i, c in enumerate(clusters, start=1):
        c.rank = i
    return clusters


def triage(claims: Sequence[BatchClaim], k: Optional[int] = None) -> TriageResult:
    """Cluster and rank a batch. `k` overrides the elbow choice (tests)."""
    claims = list(claims)
    if len(claims) < MIN_BATCH:
        raise ValueError(f"batch triage needs at least {MIN_BATCH} denied claims, got {len(claims)}")
    X, names = encode(claims)
    n_distinct = len({tuple(row) for row in np.round(X, 9)})
    curve = elbow(X, k_range(len(claims), n_distinct))
    chosen = k if k is not None else choose_k(curve)
    labels = KMeans(n_clusters=chosen, n_init=10, random_state=KMEANS_SEED).fit_predict(X)
    groups = [[c for c, lab in zip(claims, labels) if lab == i] for i in range(chosen)]
    return TriageResult(claims, chosen, curve, rank_clusters(groups), names)
