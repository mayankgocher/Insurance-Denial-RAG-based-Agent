"""
Stage 6: batch triage (CLAUDE.md §11), offline.

The acceptance points of §14: the encoding is one-hot (no integer-coded
categories), the elbow curve is computed and k chosen from it, and clusters
are ranked by expected recovery. Plus the manager summary's fallback and
number check. The endpoint itself is tested in test_api.py.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from app.batch.summary import summarize
from app.batch.triage import (FEATURE_WEIGHTS, BatchClaim, choose_k, encode, k_range, rank_clusters, triage)
from app.llm.client import LLM, LLMError, LLMResponse
from app.stats.recovery import RecoveryEstimate, StatsLevel

NO_ESTIMATE = RecoveryEstimate(StatsLevel.NONE, 0, 0, False, ())


def est(recovered: int, finished: int) -> RecoveryEstimate:
    return RecoveryEstimate(StatsLevel.PAYER_CARC, recovered, finished, finished < 20, ())


def claim(i, payer="AETNA", carc="50", cpt="27447", amount=1000.0, estimate=None) -> BatchClaim:
    return BatchClaim(f"C{i}", payer, carc, cpt, amount, estimate or est(1, 2))


def columns(names, block):
    return [i for i, n in enumerate(names) if n.startswith(block + "__")]


# ── encoding ─────────────────────────────────────────────────────────────

def test_categoricals_are_one_hot_so_every_payer_is_equally_far_apart():
    """The old bug: label-encoded payers made Aetna 'closer' to one payer than another."""
    claims = [claim(i, payer=p) for i, p in enumerate(["AETNA", "CIGNA", "UHC", "MEDICARE"])]
    X, names = encode(claims)
    payer_cols = columns(names, "payer")
    assert len(payer_cols) == 4                                   # one column per payer, not one integer column
    assert set(np.unique(X[:, payer_cols])) == {0.0, FEATURE_WEIGHTS["payer"]}
    assert (np.count_nonzero(X[:, payer_cols], axis=1) == 1).all()   # exactly one payer column set per claim
    distances = {round(float(np.linalg.norm(X[a] - X[b])), 9) for a, b in itertools.combinations(range(4), 2)}
    assert distances == {round(np.sqrt(2) * FEATURE_WEIGHTS["payer"], 9)}


def test_weights_and_scaling_per_block():
    claims = [claim(1, carc="50", cpt="27447", amount=100), claim(2, carc="29", cpt="97110", amount=5000),
              claim(3, carc="18", cpt="97140", amount=800)]
    X, names = encode(claims)
    assert set(np.unique(X[:, columns(names, "carc")])) == {0.0, 3.0}
    assert set(np.unique(X[:, columns(names, "cpt")])) == {0.0, 1.5}
    amount = X[:, columns(names, "log_amount")].ravel()
    assert abs(amount.mean()) < 1e-9 and abs(amount.std() - 1.0) < 1e-9     # standard-scaled log(amount), weight 1
    assert len(names) == 3 + 1 + 3 + 1                                         # carc, payer, cpt one-hot + amount


# ── choosing k ───────────────────────────────────────────────────────────

def test_k_range_is_2_to_min_10_and_n_minus_1():
    assert k_range(5, 5) == [2, 3, 4]
    assert k_range(100, 80) == list(range(2, 11))
    assert k_range(100, 4) == [2, 3, 4]                     # never more clusters than distinct rows


def test_choose_k_picks_the_elbow():
    assert choose_k([(2, 100.0), (3, 20.0), (4, 15.0), (5, 12.0), (6, 10.0)]) == 3
    assert choose_k([(2, 100.0), (3, 90.0), (4, 30.0), (5, 25.0), (6, 22.0)]) == 4


def test_three_separate_groups_give_three_pure_clusters():
    groups = [("AETNA", "50", "27447", 30000.0), ("CIGNA", "29", "97110", 150.0), ("UHC", "18", "97140", 120.0)]
    claims = [claim(f"{g}{i}", payer=p, carc=c, cpt=t, amount=a * (1 + i / 100))
              for g, (p, c, t, a) in enumerate(groups) for i in range(6)]
    result = triage(claims)
    assert [k for k, _ in result.inertia] == list(range(2, 11))
    assert result.k == 3
    assert sorted(len(c.claims) for c in result.clusters) == [6, 6, 6]
    assert all(c.purity["all"] == 1.0 for c in result.clusters)


# ── ranking ──────────────────────────────────────────────────────────────

def test_clusters_ranked_by_expected_recovery_and_no_estimate_counts_zero():
    small_but_likely = [claim(1, amount=1000, estimate=est(9, 10)), claim(2, amount=1000, estimate=est(9, 10))]
    big_but_unlikely = [claim(3, carc="29", amount=10000, estimate=est(1, 10)),
                        claim(4, carc="29", amount=50000, estimate=NO_ESTIMATE)]
    ranked = rank_clusters([big_but_unlikely, small_but_likely])
    assert [c.carc for c in ranked] == ["50", "29"]
    assert ranked[0].expected_recovery == pytest.approx(1800.0)        # 2 x 1000 x 0.9
    assert ranked[1].expected_recovery == pytest.approx(1000.0)        # 10000 x 0.1 + 50000 x 0 (no estimate)
    assert ranked[1].no_estimate == 1 and ranked[1].total_amount == 60000
    assert [c.rank for c in ranked] == [1, 2]


def test_label_is_the_most_common_value_with_purity():
    ranked = rank_clusters([[claim(1, payer="AETNA"), claim(2, payer="AETNA"), claim(3, payer="CIGNA"),
                             claim(4, payer="AETNA", cpt="27130")]])
    c = ranked[0]
    assert (c.payer, c.carc, c.cpt) == ("AETNA", "50", "27447")
    assert c.purity == {"payer": 0.75, "carc": 1.0, "cpt": 0.75, "all": 0.5}
    assert c.label.startswith("Aetna · CARC 50 (medical_necessity) · 27447")


def test_label_says_mixed_when_under_half_the_cluster_shares_a_value():
    ranked = rank_clusters([[claim(1, payer="AETNA"), claim(2, payer="CIGNA", cpt="27130"),
                             claim(3, payer="UHC", cpt="27130")]])
    label = ranked[0].label
    assert label.startswith("mixed payers (most common: ")                # 1 of 3 each
    assert "CARC 50 (medical_necessity)" in label and "mixed denial codes" not in label
    assert "· 27130 " in label and "mixed procedures" not in label     # 2 of 3 share 27130


# ── manager summary ──────────────────────────────────────────────────────

class ScriptedClient:
    def __init__(self, reply=None, fail=False):
        self.reply, self.fail, self.calls = reply, fail, 0

    def complete(self, messages, *, temperature, json_mode):
        self.calls += 1
        if self.fail:
            raise LLMError("unreachable")
        return LLMResponse(text=json.dumps(self.reply), model="fake", prompt_tokens=50, completion_tokens=10)


def small_result():
    claims = [claim(i, carc=c, amount=a) for i, (c, a) in enumerate([("50", 9000), ("50", 9100), ("29", 100),
                                                                       ("29", 110), ("18", 90), ("18", 95)])]
    return triage(claims, k=3)


def test_summary_is_one_call_and_flags_invented_numbers():
    client = ScriptedClient({"summary": "Start with the knee cluster; it could bring back $123,456."})
    s = summarize(LLM(client), small_result())
    assert client.calls == 1 and s.status == "ok"
    assert s.unsupported_numbers == ["123,456"]


def test_summary_falls_back_to_code_when_the_llm_is_unreachable():
    result = small_result()
    s = summarize(LLM(ScriptedClient(fail=True)), result)
    assert s.status == "fallback" and result.clusters[0].label in s.text and "Written by code" in s.text
