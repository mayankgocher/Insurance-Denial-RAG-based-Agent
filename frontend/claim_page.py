"""
Page 1: analyse one denial (CLAUDE.md §12).

Two ways in:
  - Denial code: an example case, or dropdowns (patient, payer, procedure
    code, denial code) plus a few extras per code -> POST /analysis/build.
    An example that is a stored claim is sent as POST /analysis/claim while
    its fields are left unchanged.
  - Free-text reason: payer, procedure code and the payer's wording ->
    POST /analysis/free-text (the LLM picks one of 5 retrieved CARC codes).

The dropdown labels use the project's lookup tables (app/core): they are
static code lists, not analysis. Every analysis comes from the API.
"""

from __future__ import annotations

import html
import random
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from app.core.carc import carc_table, get_carc
from app.core.enums import Payer
from app.core.payers import PAYER_KEY_TO_NAME
from app.core.procedures import PROCEDURES
from frontend import api_client as api

NEW = "new"
PAYERS = [Payer.AETNA.value, Payer.CIGNA.value, Payer.UHC.value, Payer.MEDICARE.value]
PAYER_NAME = {p.value: name for p, name in PAYER_KEY_TO_NAME.items()}

FAMILY_LABEL = {"knee_replacement": "Knee", "hip_replacement": "Hip", "lumbar_mri": "Lumbar MRI"}
CPT_OPTIONS = list(PROCEDURES)                     # §6.4 order: knee, hip, lumbar MRI, then the rest

# The 10 denial codes present in the generated data, with plain labels (our wording).
DATA_CODES = {
    "29": "Filed after the payer's time limit",
    "16": "Missing or invalid information on the claim",
    "18": "Duplicate claim",
    "197": "No prior authorization",
    "50": "Not medically necessary",
    "4": "Modifier missing or inconsistent with the procedure",
    "27": "Coverage had ended on the service date",
    "97": "Included in another service already paid",
    "204": "Not covered by the patient's plan",
    "96": "Non-covered charge",
}
OTHER = "other"

# X12 claim delay reason codes (the 837's delay reason field), for CARC 29.
DELAY_REASONS = {
    "": "(none on the claim)", "1": "1 · Proof of eligibility unknown or unavailable", "2": "2 · Litigation",
    "3": "3 · Authorization delays", "7": "7 · Third-party processing delay",
    "8": "8 · Delay in eligibility determination", "9": "9 · Original claim rejected or denied",
    "10": "10 · Administration delay in the prior approval process", "11": "11 · Other",
    "15": "15 · Natural disaster",
}
# Sample wordings for free-text mode. Prior auth and duplicate are the stage 4 test wordings
# (logs/stage-4-free-text-fix.txt: -> 197, -> 18). Stage 4 had no missing-information wording; this
# one was checked against the API to map to 16 (logs/stage-7-review-fixes-smoke.txt).
SAMPLE_WORDINGS = {
    "Prior authorization": "Services were rendered without obtaining the required prior authorization.",
    "Duplicate": "This claim duplicates a claim previously processed for the same service and date.",
    "Missing information": "This claim has a billing error and lacks the information needed for adjudication.",
}

RARCS = {"N290": "N290 · rendering provider ID missing or invalid", "M76": "M76 · diagnosis missing or invalid"}

# CARC 29 demo default: service date, and a received date 400 days later. That is past every
# filing limit the corpus states (Cigna 90 days, Medicare 12 months), so the demo shows a real late
# claim. Aetna's and UHC's documents state no limit, so for them the analysis abstains.
LATE_SERVICE_DATE = date(2025, 8, 1)
LATE_FILING_DAYS = 400

STEPS = ("1 category (CARC table) · 2 claim facts (code + database) · 3 policy retrieval · "
         "4 rule extraction (LLM) · 5 verdict (code) · 6 recovery statistics · 7 explanation (LLM) · "
         "8 appeal letter (LLM, when warranted)")

VERDICT_STYLE = {
    "probable_payer_error": ("#1b7f3b", "PROBABLE PAYER ERROR", "the denial looks wrong: appeal"),
    "valid_denial": ("#b42318", "VALID DENIAL", "the payer's rule was applied correctly: correct the claim or write off"),
    "needs_human_review": ("#b54708", "NEEDS HUMAN REVIEW", "the documents or data do not settle it"),
}
CITATION = re.compile(r"\[((?:S|C)\d+)\]")


# ── cached lookups ───────────────────────────────────────────────────────

@st.cache_data(ttl=600, show_spinner=False)
def patients() -> List[Dict[str, Any]]:
    return api.get("/patients")


@st.cache_data(ttl=600, show_spinner=False)
def examples() -> List[Dict[str, Any]]:
    return api.get("/examples")


def patient_map() -> Dict[str, Dict[str, Any]]:
    return {p["patient_id"]: p for p in patients()}


def cpt_label(cpt: str) -> str:
    info = PROCEDURES.get(cpt)
    if not info:
        return cpt
    group = FAMILY_LABEL.get(info.family.value if info.family else "", "Other")
    return f"{group} · {cpt} · {info.text}"


def carc_label(code: str) -> str:
    if code == OTHER:
        return "Other code…"
    entry = get_carc(code)
    return f"{code} · {DATA_CODES.get(code) or (entry.description[:70] if entry else '')}"


# ── inputs ───────────────────────────────────────────────────────────────

def patient_payer_cpt(prefix: str) -> Tuple[str, str, str]:
    """Patient (or new), payer (locked to the patient's payer for existing patients), procedure code."""
    pmap = patient_map()
    patient = st.selectbox("Patient", [NEW] + list(pmap), key=f"{prefix}patient",
                           format_func=lambda p: "New patient (no history)" if p == NEW else pmap[p]["label"])
    if patient != NEW:
        st.session_state[f"{prefix}payer"] = pmap[patient]["payer"]      # set before the widget is drawn
    payer = st.selectbox("Payer", PAYERS, key=f"{prefix}payer", format_func=PAYER_NAME.get,
                         disabled=patient != NEW,
                         help="Locked to the patient's payer for an existing patient.")
    cpt = st.selectbox("Procedure code", CPT_OPTIONS, key=f"{prefix}cpt", format_func=cpt_label)
    return patient, payer, cpt


def apply_example() -> None:
    """Fill the dropdowns from the chosen example (on_change of the examples box)."""
    choice = st.session_state.get("example_choice")
    st.session_state.pop("example", None)
    ex = next((e for e in examples() if e["id"] == choice), None)
    if ex is None:
        return
    if ex["kind"] == "claim":
        patient = api.get(f"/claims/{ex['claim_id']}")["subscriber_id"]
    else:
        patient = ex["build"]["patient_id"]
    fields = {"f_patient": patient, "f_payer": ex["payer"], "f_cpt": ex["cpt"],
              "f_carc": ex["carc"] if ex["carc"] in DATA_CODES else OTHER}
    if ex["carc"] not in DATA_CODES:
        fields["f_other_carc"] = ex["carc"]
    st.session_state.update(fields)
    st.session_state["example"] = {"ex": ex, "fields": (patient, ex["payer"], ex["cpt"], ex["carc"])}


def fill_sample_wording() -> None:
    choice = st.session_state.get("t_sample")
    if choice:
        st.session_state["t_text"] = SAMPLE_WORDINGS[choice]


def randomize() -> None:
    """Fill the four dropdowns with a random existing patient, their payer, a procedure and a denial code."""
    pmap = patient_map()
    patient = random.choice(list(pmap))
    st.session_state.update({"f_patient": patient, "f_payer": pmap[patient]["payer"],
                             "f_cpt": random.choice(CPT_OPTIONS), "f_carc": random.choice(list(DATA_CODES)),
                             "example_choice": None})
    st.session_state.pop("example", None)


def extras(carc: str) -> Dict[str, Any]:
    """The extra inputs for the chosen code (§12), pre-filled with defaults."""
    out: Dict[str, Any] = {}
    if carc == "29":
        c1, c2, c3 = st.columns(3)
        service = c1.date_input("Service date", LATE_SERVICE_DATE, key="x_service")
        received = c2.date_input("Received date", service + timedelta(days=LATE_FILING_DAYS),
                                 key=f"x_received_{service.isoformat()}")
        delay = c3.selectbox("Delay reason code", list(DELAY_REASONS), format_func=DELAY_REASONS.get, key="x_delay")
        st.caption(f"Pre-filled {LATE_FILING_DAYS} days after service: past Cigna's 90-day and Medicare's "
                   "12-month filing limits. Aetna's and UHC's documents state no limit, so for them the "
                   "analysis abstains.")
        out.update(service_date=service.isoformat(), received_date=received.isoformat(), delay_reason=delay or None)
    elif carc == "197":
        out["auth_on_claim"] = st.checkbox("Authorization number is on the claim", value=False, key="x_auth")
    elif carc == "16":
        c1, c2 = st.columns(2)
        out["rarc"] = c1.selectbox("Remark code (RARC)", list(RARCS), format_func=RARCS.get, key="x_rarc")
        out["blank_rarc_field"] = c2.checkbox("That field is really empty on the claim", value=True, key="x_blank")
    elif carc == "18":
        replacement = st.checkbox("This is a replacement claim (frequency code 7)", value=False, key="x_replacement")
        out["frequency"] = "7" if replacement else "1"
    elif carc == "50":
        st.caption("No extra input: the patient's conservative-care history is looked up from their claims.")
    return out


# ── running an analysis ──────────────────────────────────────────────────

def run(endpoint: str, body: Dict[str, Any], *, letter_request: Optional[Dict[str, Any]],
        label: str = "Analysing the claim…") -> None:
    """Call the API with a status box. The API answers in one response, so the steps are listed, not streamed."""
    with st.status(label, expanded=True) as status:
        st.write("Steps: " + STEPS)
        try:
            out = api.post(endpoint, body)
        except api.ApiError as exc:
            status.update(label="The analysis failed", state="error")
            st.error(str(exc))
            return
        analysis = out.get("analysis", out) if endpoint == "/analysis/free-text" else out
        if analysis:
            secs = analysis["usage"]["seconds_by_step"]
            st.write("Time per step: " + " · ".join(f"{k} {v:.1f} s" for k, v in secs.items() if k != "total"))
            status.update(label=f"Done in {secs.get('total', 0):.1f} s", state="complete", expanded=False)
        else:
            status.update(label="Done: no code matched the text", state="complete", expanded=False)
    st.session_state["result"] = {"endpoint": endpoint, "out": out, "letter_request": letter_request}


def analyse_from_dropdowns(patient: str, payer: str, cpt: str, carc: str, extra: Dict[str, Any]) -> None:
    ex = st.session_state.get("example")
    if ex and ex["ex"]["kind"] == "claim" and ex["fields"] == (patient, payer, cpt, carc):
        claim = {"claim_id": ex["ex"]["claim_id"]}
        run("/analysis/claim", claim, letter_request={"claim": claim})
        return
    spec = {"patient_id": patient, "payer": payer, "cpt": cpt, "carc": carc, **extra}
    run("/analysis/build", spec, letter_request={"build": spec})


# ── rendering ────────────────────────────────────────────────────────────

def verdict_badge(v: Dict[str, Any], category: str) -> None:
    colour, title, meaning = VERDICT_STYLE.get(v["verdict"], ("#475467", v["verdict"].upper(), ""))
    st.markdown(
        f"<div style='border-left:10px solid {colour};background:{colour}14;padding:14px 18px;border-radius:6px'>"
        f"<div style='color:{colour};font-size:1.6rem;font-weight:700'>{title}</div>"
        f"<div style='color:{colour};margin-bottom:6px'>{html.escape(meaning)} · category "
        f"<code>{html.escape(category)}</code></div>"
        f"<div>{html.escape(v['reason'])}</div></div>", unsafe_allow_html=True)


def claim_summary(out: Dict[str, Any]) -> None:
    c = out["claim"]
    cols = st.columns(4)
    cols[0].markdown(f"**Claim** `{c['claim_id']}`  \n{PAYER_NAME.get(c['payer'], c['payer'])} · {c['insurance_type'] or ''}")
    cols[1].markdown(f"**Procedure** {c['cpt']}  \n{c['procedure']}")
    cols[2].markdown(f"**Denial** CARC {c['carc']}" + (f" + {', '.join(c['rarcs'])}" if c["rarcs"] else "")
                     + f"  \n{c['carc_description'] or ''}")
    cols[3].markdown(f"**Billed** ${c['amount']:,.2f}  \nservice {c['service_from']} · received {c['received_date']}")
    if out.get("build_notes"):
        with st.expander("How the claim was built (defaults used)"):
            for note in out["build_notes"]:
                st.markdown(f"- {note}")


def facts_table(facts: Dict[str, Any]) -> None:
    rows = []
    for key, value in facts.items():
        if key in ("category", "needs"):
            continue
        if isinstance(value, list):
            value = f"{len(value)} claims" if key.endswith("_ids") else ", ".join(map(str, value)) or "—"
        rows.append({"fact": key.replace("_", " "), "value": "—" if value is None else str(value)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def rules_block(rules: Dict[str, Any]) -> None:
    if rules["status"] == "not_needed":
        st.caption("No policy threshold is needed for this category: the verdict uses the claim facts only.")
        return
    st.markdown(f"Status: `{rules['status']}`" + (f" · formal PT: `{rules['pt_status']}`" if rules.get("pt_status") else ""))
    if rules.get("summary"):
        st.markdown(f"_{rules['summary']}_")
    for v in rules.get("values") or []:
        mark = "✅ used" if v.get("accepted") else "❌ rejected"
        converted = f" → {v['converted']}" if v.get("converted") is not None else ""
        st.markdown(f"**{v['name'].replace('_', ' ')}**: {v['value']:g} {v.get('unit') or ''}{converted} "
                    f"· {mark} · [{v.get('source_id')}]  \n<small>{html.escape(v.get('reason') or '')}</small>",
                    unsafe_allow_html=True)
        if v.get("quote"):
            st.markdown(f"> “{v['quote']}”")
    applied = {k: v for k, v in (rules.get("applied") or {}).items() if v not in (None, False, [], "")}
    if applied:
        st.caption("Applied by the verdict: " + ", ".join(f"{k} = {v}" for k, v in applied.items()))
    for err in rules.get("errors") or []:
        st.caption(f"⚠️ {err}")


def stats_block(stats: Dict[str, Any]) -> None:
    if stats["percent"] is None:
        st.metric("Recovery rate of similar claims", "no estimate")
    else:
        st.metric("Recovery rate of similar claims", f"{stats['percent']}%")
    st.caption(stats["label"])
    if stats.get("small_sample"):
        st.markdown(":orange-badge[small sample (n < 20)]")


def with_citations(text: str) -> str:
    return CITATION.sub(lambda m: f":blue[**[{m.group(1)}]**]", text)


def passage(source: Dict[str, Any]) -> None:
    meta = [source.get("label") or source.get("title"), source.get("section"),
            f"page {source['page']}" if source.get("page") else None,
            f"rerank score {source['rerank_score']}" if source.get("rerank_score") is not None else None]
    st.caption(" · ".join(m for m in meta if m))
    st.markdown(f"<div style='white-space:pre-wrap;font-size:0.9rem;max-height:420px;overflow-y:auto'>"
                f"{html.escape(source['text'])}</div>", unsafe_allow_html=True)


def sources_block(out: Dict[str, Any]) -> None:
    sources = {s["id"]: s for s in out["sources"]}
    text = out["explanation"]["text"] + " " + " ".join(out["recommended_actions"])
    cited = list(dict.fromkeys(m for m in CITATION.findall(text) if m in sources))
    if cited:
        st.markdown("**Cited sources** (click to read the passage)")
        cols = st.columns(min(4, len(cited)))
        for i, sid in enumerate(cited):
            s = sources[sid]
            name = (s.get("section") or s.get("title") or "").split(" > ")[-1][:38]
            with cols[i % len(cols)].popover(f"[{sid}] {name}", width="stretch"):
                passage(s)
    others = [s for sid, s in sources.items() if sid not in cited]
    if others:
        with st.expander(f"Other retrieved passages ({len(others)})"):
            for s in others:
                st.markdown(f"**[{s['id']}]**")
                passage(s)


def letter_block(out: Dict[str, Any], letter_request: Optional[Dict[str, Any]]) -> None:
    letter = out["appeal_letter"]
    if letter["generated"]:
        if letter["verify_before_sending"]:
            st.warning("Drafted on request for a review case: verify every statement before sending.")
        st.text_area("Draft letter", letter["text"], height=420, key=f"letter_{out['claim']['claim_id']}")
        st.download_button("Download letter (.txt)", letter["text"], file_name=f"appeal_{out['claim']['claim_id']}.txt")
        if letter.get("unsupported_numbers"):
            st.caption(f"⚠️ Numbers in the letter not found in its input: {', '.join(letter['unsupported_numbers'])}")
        return
    st.caption(letter.get("note") or "No letter.")
    if out["verdict"]["verdict"] == "needs_human_review" and letter_request:
        if st.button("Draft an appeal letter anyway (verify before sending)"):
            run("/analysis/appeal-letter", letter_request, letter_request=letter_request,
                label="Re-running the analysis and drafting the letter…")
            st.rerun()


def render_analysis(out: Dict[str, Any], letter_request: Optional[Dict[str, Any]]) -> None:
    verdict_badge(out["verdict"], out["category"])
    for caveat in out["verdict"]["caveats"]:
        st.warning(caveat)
    st.write("")
    claim_summary(out)
    st.divider()

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Explanation")
        st.markdown(with_citations(out["explanation"]["text"]))
        if out["explanation"]["status"] != "ok":
            st.caption("The LLM explanation was not available; the text above was written by code.")
        for key, text in (("removed_citations", "Citations removed (not in the context)"),
                          ("unsupported_numbers", "Numbers not found in the input")):
            if out["explanation"].get(key):
                st.caption(f"⚠️ {text}: {', '.join(out['explanation'][key])}")
        sources_block(out)
        st.subheader("Recommended actions")
        for action in out["recommended_actions"]:
            st.markdown(f"- {with_citations(action)}")
        for gap in out.get("retrieval_gaps") or []:
            st.caption(f"ℹ️ {gap}")
    with right:
        st.subheader("Recovery statistics")
        stats_block(out["statistics"])
        st.subheader("Claim facts")
        facts_table(out["facts"])
        st.subheader("Rules read from the policy")
        rules_block(out["rules"])

    st.divider()
    st.subheader("Appeal letter")
    letter_block(out, letter_request)
    u = out["usage"]
    st.caption(f"LLM calls {u['llm_calls']} · tokens {u['prompt_tokens'] + u['completion_tokens']:,} · "
               f"{u['total_seconds']:.1f} s")


def render_mapping(mapping: Dict[str, Any]) -> None:
    st.subheader("Free-text reason → denial code")
    code = mapping["code"]
    st.markdown(f"Text: “{mapping['text']}”  \nChosen code: **{code or 'none'}** (category `{mapping['category']}`)"
                f" · {mapping.get('reason') or ''}")
    st.dataframe(pd.DataFrame(mapping["candidates"]), hide_index=True, width="stretch")
    st.caption("The 5 candidates come from a search over the official CARC descriptions; the LLM may only pick "
               "one of them, or none.")


# ── page ─────────────────────────────────────────────────────────────────

def render() -> None:
    st.title("Analyze a denial")
    st.caption("Verdicts are decided by code from the claim facts and the payer's published rules. "
               "The LLM reads the policy text, explains, and drafts letters.")
    try:
        patients()
        examples()
    except api.ApiError as exc:
        st.error(f"{exc}\n\nStart the API first: `uvicorn app.api.main:app --port 8000`")
        return

    opened = st.session_state.pop("open_claim_id", None)            # from the batch page
    if opened:
        claim = {"claim_id": opened}
        run("/analysis/claim", claim, letter_request={"claim": claim}, label=f"Analysing claim {opened}…")

    mode = st.radio("Denial reason given as", ["Denial code", "Free-text reason"], horizontal=True, key="mode")
    if mode == "Denial code":
        ex_by_id = {e["id"]: e for e in examples()}
        st.selectbox("Example cases", [None] + list(ex_by_id), key="example_choice", on_change=apply_example,
                     format_func=lambda i: "— choose an example to fill the form —" if i is None else ex_by_id[i]["title"])
        ex = st.session_state.get("example")
        if ex:
            st.caption(f"Why it is interesting: {ex['ex']['why']}")
        c1, c2 = st.columns(2)
        with c1:
            patient, payer, cpt = patient_payer_cpt("f_")
        with c2:
            carc = st.selectbox("Denial code (CARC)", list(DATA_CODES) + [OTHER], key="f_carc", format_func=carc_label)
            if carc == OTHER:
                table = carc_table()
                carc = st.selectbox("Search the full CARC list", sorted(table), key="f_other_carc",
                                    format_func=lambda c: f"{c} · {table[c].description[:90]}")
        stored = ex and ex["ex"]["kind"] == "claim" and ex["fields"] == (patient, payer, cpt, carc)
        if stored:
            st.info(f"Example uses the stored claim {ex['ex']['claim_id']} as it is (change any field to build a new claim).")
            extra = {}
        else:
            extra = extras(carc)
        b1, b2, _ = st.columns([1, 1, 4])
        b2.button("Randomize", on_click=randomize)
        if b1.button("Analyze", type="primary"):
            analyse_from_dropdowns(patient, payer, cpt, carc, extra)
    else:
        c1, c2 = st.columns(2)
        with c1:
            patient, payer, cpt = patient_payer_cpt("t_")
        with c2:
            st.selectbox("Sample wordings", [None] + list(SAMPLE_WORDINGS), key="t_sample",
                         on_change=fill_sample_wording,
                         format_func=lambda k: "— fill the box with a sample wording —" if k is None else k)
            text = st.text_area("The payer's denial reason, as written", key="t_text", height=130,
                                placeholder="e.g. The service was performed without obtaining approval in advance.")
        if st.button("Analyze", type="primary", disabled=len((text or "").strip()) < 3):
            body = {"payer": payer, "cpt": cpt, "text": text, "patient_id": patient}
            run("/analysis/free-text", body, letter_request=None)
            result = st.session_state.get("result")
            if result and result["out"].get("mapping", {}).get("code"):
                code = result["out"]["mapping"]["code"]
                result["letter_request"] = {"build": {"patient_id": patient, "payer": payer, "cpt": cpt, "carc": code}}

    result = st.session_state.get("result")
    if not result:
        return
    st.divider()
    out = result["out"]
    if result["endpoint"] == "/analysis/free-text":
        render_mapping(out["mapping"])
        if out["analysis"] is None:
            st.info(out.get("note", "No analysis."))
            return
        out = out["analysis"]
    render_analysis(out, result["letter_request"])
