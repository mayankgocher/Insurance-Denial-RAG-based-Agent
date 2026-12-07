"""
Page 2: batch triage (CLAUDE.md §11, §12).

A sample of stored denials (size and seed) -> POST /batch/triage -> the
manager summary, the elbow curve with the chosen k, the ranked clusters
with their payer breakdown and top claims. A claim can be opened on page 1.
All numbers come from the API; this page only draws them.
"""

from __future__ import annotations

from typing import Any, Dict

import altair as alt
import pandas as pd
import streamlit as st

from frontend import api_client as api
from frontend.claim_page import PAYER_NAME


def money(x: float) -> str:
    return f"${x:,.0f}"


def pct(x: float) -> str:
    """Half up, like the API's summary (Python's :.0% rounds 0.125 to 12%, the summary says 13%)."""
    return f"{int(x * 100 + 0.5)}%"


def elbow_chart(out: Dict[str, Any]) -> alt.Chart:
    df = pd.DataFrame(out["elbow"])
    df["chosen"] = df["k"] == out["k"]
    line = alt.Chart(df).mark_line(point=True).encode(
        x=alt.X("k:O", title="number of clusters k", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("inertia:Q", title="inertia (within-cluster spread)", scale=alt.Scale(zero=False)),
        tooltip=["k", alt.Tooltip("inertia:Q", format=",.1f")])
    chosen = alt.Chart(df[df["chosen"]]).mark_point(size=260, filled=True, color="#d92d20").encode(x="k:O", y="inertia:Q")
    label = alt.Chart(df[df["chosen"]]).mark_text(dy=-18, color="#d92d20", fontWeight="bold").encode(
        x="k:O", y="inertia:Q", text=alt.value(f"chosen k = {out['k']}"))
    return (line + chosen + label).properties(height=280)


def cluster_table(out: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for c in out["clusters"]:
        rows.append({
            "rank": c["rank"], "cluster": c["label"], "claims": c["count"],
            "billed": money(c["total_amount"]), "expected recovery": money(c["expected_recovery"]),
            "payers": " · ".join(f"{p['name']} {p['count']}" for p in c["payer_breakdown"]),
            "CARC purity": f"{pct(c['purity']['carc'])}", "no estimate": c["claims_without_estimate"],
        })
    return pd.DataFrame(rows)


def cluster_detail(c: Dict[str, Any]) -> None:
    left, right = st.columns([2, 3], gap="large")
    with left:
        st.markdown("**Payer breakdown**")
        st.dataframe(pd.DataFrame([{"payer": p["name"], "claims": p["count"], "share": f"{pct(p['share'])}",
                                    "expected recovery": money(p["expected_recovery"])}
                                   for p in c["payer_breakdown"]]), hide_index=True, width="stretch")
        st.caption(f"Label purity: payer {pct(c['purity']['payer'])}, CARC {pct(c['purity']['carc'])}, "
                   f"CPT {pct(c['purity']['cpt'])}, all three {pct(c['purity']['all'])}")
    with right:
        st.markdown("**Top claims by expected recovery**")
        top = c["claims"][:10]
        st.dataframe(pd.DataFrame([{"claim": b["claim_id"], "payer": PAYER_NAME.get(b["payer"], b["payer"]),
                                    "CARC": b["carc"], "CPT": b["cpt"], "billed": money(b["amount"]),
                                    "expected": money(b["expected_recovery"]), "recovery estimate": b["recovery"]}
                                   for b in top]), hide_index=True, width="stretch")
        pick, go = st.columns([3, 1])
        claim_id = pick.selectbox("Open a claim on the analysis page", [b["claim_id"] for b in c["claims"]],
                                  key=f"open_{c['rank']}", label_visibility="collapsed")
        if go.button("Analyze", key=f"go_{c['rank']}"):
            st.session_state["open_claim_id"] = claim_id
            st.switch_page(st.session_state["_analyze_page"])


def render() -> None:
    st.title("Batch triage")
    st.caption("Many denials in, groups out, ranked by expected recovery (amount × the recovery rate of similar "
               "past claims). Grouping is KMeans over denial code, payer, procedure and amount; one LLM call "
               "writes the summary from the computed numbers.")
    c1, c2, c3 = st.columns([1, 1, 3])
    size = c1.number_input("Sample size", min_value=3, max_value=1000, value=100, step=10)
    seed = c2.number_input("Seed", min_value=0, value=2026, step=1)
    c3.write("")
    if c3.button("Run triage", type="primary"):
        with st.status("Triaging the batch…", expanded=True) as status:
            st.write("Recovery estimate per claim → one-hot encoding → KMeans for k = 2…10 → elbow → "
                     "rank clusters → manager summary (one LLM call)")
            try:
                st.session_state["batch"] = api.post("/batch/triage", {"sample": int(size), "seed": int(seed)})
                status.update(label="Done", state="complete", expanded=False)
            except api.ApiError as exc:
                status.update(label="Triage failed", state="error")
                st.error(str(exc))

    out = st.session_state.get("batch")
    if not out:
        return
    m = st.columns(3)
    m[0].metric("Denied claims", out["n_claims"])
    m[1].metric("Billed", money(out["total_amount"]))
    m[2].metric("Expected recovery", money(out["expected_recovery"]))
    m = st.columns(3)
    m[0].metric("Clusters (k)", out["k"])
    m[1].metric("Claims without an estimate", out["claims_without_estimate"])

    st.subheader("Manager summary")
    st.markdown(out["summary"]["text"])
    note = "written by the LLM from the numbers below" if out["summary"]["status"] == "ok" else "written by code (LLM unavailable)"
    st.caption(f"Summary {note}. Expected recovery is an estimate from past recovery rates, not a promise.")
    if out["summary"]["unsupported_numbers"]:
        st.caption(f"⚠️ Numbers in the summary not found in its input: {', '.join(out['summary']['unsupported_numbers'])}")

    st.subheader("Clusters, ranked by expected recovery")
    st.dataframe(cluster_table(out), hide_index=True, width="stretch",
                 column_config={"cluster": st.column_config.TextColumn(width="large")})
    st.caption(out["out_of_scope"] + " Clusters follow denial type and cost; payers are shown per cluster.")

    st.subheader("Cluster details")
    for c in out["clusters"]:
        with st.expander(f"#{c['rank']} · {c['label']} — {c['count']} claims, {money(c['expected_recovery'])} expected"):
            cluster_detail(c)
    st.subheader("Choosing k (elbow)")
    st.altair_chart(elbow_chart(out), width="stretch")
    st.caption("KMeans inertia for each k. The chosen k is the point furthest below the straight line from the "
               "first to the last point of the curve.")
    u = out["usage"]
    st.caption(f"LLM calls {u['llm_calls']} · tokens {u['prompt_tokens'] + u['completion_tokens']:,}")
