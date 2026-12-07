"""
Stage 7 check: replay, against the running API, the requests the Streamlit
pages sent during the manual check, and save the responses.

    uvicorn app.api.main:app --port 8000          (in another terminal)
    python -m scripts.frontend_smoke --out logs/stage-7-review-fixes-smoke.txt

The readable summary goes to --out; the full JSON responses to the same
name with .json. The LLM text differs slightly from what the browser
showed (each call is a new run); verdicts, facts and statistics are code.
The API key is never printed; at the end the script checks both files.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from app.core.config import get_settings
from frontend import api_client as api
from frontend.claim_page import SAMPLE_WORDINGS

CASES = [
    ("Page 1 · example 'Cigna knee/hip' (build spec)", "/analysis/build",
     {"patient_id": "MBR100000078", "payer": "CIGNA", "cpt": "27447", "carc": "50"}),
    ("Page 1 · new Medicare patient, CARC 29 with the pre-filled dates", "/analysis/build",
     {"patient_id": "new", "payer": "MEDICARE", "cpt": "97140", "carc": "29", "service_date": "2025-08-01",
      "received_date": "2026-09-05", "delay_reason": None}),
    ("Page 1 · example 'UHC medical-necessity denial' (stored claim)", "/analysis/claim",
     {"claim_id": "SYN-26-000243"}),
    ("Page 1 · same claim, 'Draft an appeal letter anyway'", "/analysis/appeal-letter",
     {"claim": {"claim_id": "SYN-26-000243"}}),
    ("Page 1 · example 'Aetna knee/hip gap' (stored claim)", "/analysis/claim", {"claim_id": "SYN-26-000672"}),
    ("Page 1 · free text (prior approval wording, stage 7 manual check)", "/analysis/free-text",
     {"payer": "AETNA", "cpt": "27447", "patient_id": "new",
      "text": "Services were provided without obtaining the required approval from the plan in advance."}),
] + [
    (f"Page 1 · free text, sample wording '{label}'", "/analysis/free-text",
     {"payer": "AETNA", "cpt": "27447", "patient_id": "new", "text": text})
    for label, text in SAMPLE_WORDINGS.items()
] + [
    ("Page 2 · batch triage, sample 100, seed 2026", "/batch/triage", {"sample": 100, "seed": 2026}),
    ("Page 2 → page 1 · open SYN-26-005606 from cluster #1", "/analysis/claim", {"claim_id": "SYN-26-005606"}),
]


UNSUPPORTED: list = []          # per explanation: how many numbers were not in its input


def describe(emit, endpoint: str, out: dict) -> None:
    if endpoint == "/batch/triage":
        emit(f"  {out['n_claims']} claims, ${out['total_amount']:,.0f} billed, expected ${out['expected_recovery']:,.0f}; "
             f"k={out['k']}; elbow {[(e['k'], e['inertia']) for e in out['elbow']]}")
        for c in out["clusters"]:
            payers = ", ".join(f"{p['name']} {p['count']}" for p in c["payer_breakdown"])
            emit(f"  #{c['rank']} {c['label']} | {c['count']} claims, expected ${c['expected_recovery']:,.0f} | {payers}")
        emit(f"  summary ({out['summary']['status']}; unsupported numbers {out['summary']['unsupported_numbers'] or 'none'}):")
        emit(f"    {out['summary']['text']}")
        return
    if endpoint == "/analysis/free-text":
        m = out["mapping"]
        emit(f"  mapping: code {m['code']} ({m['category']}); candidates {[c['code'] for c in m['candidates']]}; {m['reason']}")
        if out["analysis"] is None:
            emit(f"  no analysis: {out.get('note')}")
            return
        out = out["analysis"]
    v, s, u = out["verdict"], out["statistics"], out["usage"]
    emit(f"  verdict: {v['line']}")
    for c in v["caveats"]:
        emit(f"  caveat: {c}")
    emit(f"  statistics: {s['label']}")
    emit(f"  rules: {out['rules']['status']}; " + "; ".join(
        f"{x['name']} {x['value']} {x.get('unit') or ''} [{x.get('source_id')}] {'used' if x.get('accepted') else 'rejected'}: \"{x.get('quote')}\""
        for x in out["rules"].get("values") or []))
    emit(f"  sources: {[s_['id'] for s_ in out['sources']]}; removed citations {out['explanation']['removed_citations']}; "
         f"unsupported numbers in the explanation {out['explanation']['unsupported_numbers']}")
    UNSUPPORTED.append(len(out["explanation"]["unsupported_numbers"]))
    letter = out["appeal_letter"]
    emit(f"  letter: {'yes' if letter['generated'] else 'no'}"
         + (f" (verify banner: {letter['verify_before_sending']}; cited {letter['cited_source_ids']})" if letter["generated"] else f" — {letter['note']}"))
    emit(f"  usage: {u['llm_calls']} LLM calls, {u['prompt_tokens'] + u['completion_tokens']} tokens, {u['total_seconds']:.1f} s")
    emit(f"  explanation: {out['explanation']['text']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="logs/stage-7-api-responses.txt")
    args = parser.parse_args()
    out_txt, out_json = Path(args.out), Path(args.out).with_suffix(".json")
    responses = []
    with out_txt.open("w", encoding="utf-8") as fh:
        def emit(text: str = "") -> None:
            fh.write(text + "\n")
            fh.flush()
            print(text, flush=True)

        emit(f"Stage 7: requests the Streamlit pages send, replayed against {api.base_url()}")
        emit(f"health: {api.get('/health')}")
        for title, endpoint, body in CASES:
            emit(f"\n=== {title}\nPOST {endpoint} {json.dumps(body)}")
            t = time.perf_counter()
            try:
                out = api.post(endpoint, body)
            except api.ApiError as exc:
                emit(f"  FAILED: {exc}")
                continue
            emit(f"  HTTP 200 in {time.perf_counter() - t:.1f} s")
            describe(emit, endpoint, out)
            responses.append({"case": title, "endpoint": endpoint, "request": body, "response": out})
    with out_txt.open("a", encoding="utf-8") as fh:
        line = (f"\nExplanations: {len(UNSUPPORTED)}; with unsupported numbers: {sum(1 for n in UNSUPPORTED if n)} "
                f"({sum(UNSUPPORTED)} numbers in total)")
        fh.write(line + "\n")
        print(line)
    out_json.write_text(json.dumps(responses, indent=1, ensure_ascii=False), encoding="utf-8")

    key = get_settings().llm_api_key
    leaked = bool(key) and any(key in p.read_text(encoding="utf-8") for p in (out_txt, out_json))
    with out_txt.open("a", encoding="utf-8") as fh:
        fh.write(f"\nAPI key check: the key is {'PRESENT - DO NOT COMMIT' if leaked else 'not present'} in this log "
                 f"or {out_json.name}.\n")
    print(f"wrote {out_txt} and {out_json}; API key present: {leaked}")
    sys.exit(1 if leaked else 0)


if __name__ == "__main__":
    main()
