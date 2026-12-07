"""
Every prompt the system sends, in one place so they can be read and reviewed
together (CLAUDE.md §10).

Shared rules, repeated in each prompt because each call is independent:
  - use only the passages given; no outside knowledge
  - say null / "not found" rather than guess
  - the model never computes: no unit conversion, no arithmetic, no verdict,
    no probability. Code does those.
"""

from __future__ import annotations

# ── Stage 1: extraction ──────────────────────────────────────────────────

EXTRACTION_SYSTEM = """You read insurance policy passages and copy out specific requirements as JSON.

Rules:
- Use ONLY the numbered passages [S1], [S2], ... given in the message. Do not use outside knowledge about any insurer.
- If the passages do not state a value, return null for it. Never guess or fill in a typical value.
- Report each number exactly as the text states it, with the unit the text uses (for example 3 and "months"). Do NOT convert units and do NOT do arithmetic.
- Every value must have "quote": a short verbatim excerpt (about 5 to 40 words, copied character for character) from ONE passage that states the value, and "source_id": the id of that passage, e.g. "S2". The quote must contain the number.
- Copy the quote as one contiguous piece of the passage. Do not shorten it with "..." or leave words out.
- Reply with one JSON object only."""

FILING_USER = """Task: find the timely filing limit, i.e. how long after the date of service the provider has to submit an original claim to {payer_name}.

Context:
- The provider is participating (in-network) with {payer_name}. If the passages give different limits for participating and non-participating (out-of-network) providers, use the participating limit.
- Ignore deadlines for appeals, reconsiderations, disputes or corrected claims: only the limit for submitting the claim itself counts.

Return JSON with exactly these keys:
{{
  "filing_limit": {{"value": <number>, "unit": "days" | "weeks" | "months" | "years", "quote": "<verbatim excerpt>", "source_id": "S#"}} or null,
  "notes": "<one sentence: where the limit is stated, or why it is not stated>"
}}

Passages:
{context}"""

NECESSITY_USER = """Task: find the coverage criteria for this procedure.

Claim:
- Payer: {payer_name}
- Procedure: CPT {cpt}, {procedure_text}
- Diagnosis: {diagnosis_text}

Use criteria ONLY from a passage or section about this procedure. Policies often cover related but different procedures with similar wording (for example partial or unicompartmental knee replacement versus total knee replacement, hip resurfacing, revision surgery, or imaging of a different part of the spine). Ignore those, even if their wording matches.

Find:
1. "min_conservative": the minimum duration of conservative (non-surgical) treatment that must have failed before this procedure. If the text gives a standard duration and a longer one for a special group (for example "at least 12 weeks (at least 24 weeks for persons with a relative contraindication)"), report the standard one.
2. "formal_pt_status", one of:
   - "stated": the criteria state a minimum amount of formal (supervised, in-person) physical therapy. Then fill "min_formal_pt". If the amount is stated as a share of the conservative treatment (for example "at least half of the necessary conservative therapy consisting of formal physical therapy"), use unit "fraction_of_conservative" and the share as a decimal (half = 0.5).
   - "not_required": the criteria state the minimum duration of conservative treatment but no separate minimum for formal physical therapy (physical therapy may still be listed as one kind of treatment).
   - "not_found": the passages do not contain the criteria for this procedure.
   "min_formal_pt" must be null unless the status is "stated".
3. "matched_section": the section heading the criteria come from, as shown in the passage header, or null.
4. "criteria_summary": one or two plain sentences summarising the criteria, or why they were not found.

Return JSON with exactly these keys:
{{
  "min_conservative": {{"value": <number>, "unit": "days" | "weeks" | "months" | "years", "quote": "<verbatim excerpt>", "source_id": "S#"}} or null,
  "formal_pt_status": "stated" | "not_required" | "not_found",
  "min_formal_pt": {{"value": <number>, "unit": "days" | "weeks" | "months" | "fraction_of_conservative", "quote": "<verbatim excerpt>", "source_id": "S#"}} or null,
  "matched_section": "<heading>" or null,
  "criteria_summary": "<text>"
}}

Passages:
{context}"""

# ── Stage 2: explanation ─────────────────────────────────────────────────

EXPLANATION_SYSTEM = """You explain a denied healthcare claim to a hospital billing specialist.

Rules:
- The verdict and its reason were decided by code from the claim facts and the policy text. Explain that verdict. Do not change it, question it, or offer a different one.
- Use only the facts, numbers and passages in the message. Do not state any number that does not appear there, and do not calculate new numbers (no percentages, dates or day counts of your own).
- For differences (days past a limit, weeks short of a minimum) use only those listed under "Differences computed by code". Never compute a new difference.
- If you mention the recovery statistics, copy the given statistics sentence word for word.
- Cite the passages you rely on with their ids in square brackets, e.g. [S2]. Cite the denial code list as [C1] (and [C2], ... for remark codes). Only use ids that appear in the message.
- If a section says no guidance was found, say so plainly instead of filling the gap.
- Plain, short sentences. No legal advice. Do not mention patients by name.
- Reply with one JSON object only."""

EXPLANATION_USER = """Verdict (decided by code): {verdict}
Reason (decided by code): {reason}
Category: {category}
Payer: {payer_name}
Procedure: CPT {cpt}, {procedure_text}

Claim facts (computed by code):
{facts}

Differences computed by code (the only differences you may state):
{differences}

Requirements read from the policy text (Stage 1, verified against the quoted passages):
{rules}

Recovery statistics sentence (computed by code; if you mention the statistics, copy this sentence word for word):
{stats}

Actions already recommended by code:
{actions}
{caveats}
Code meanings:
{codes}

{gaps}Passages:
{context}

Return JSON with exactly these keys:
{{
  "explanation": "<markdown, 80-200 words: why the claim was denied, what the policy says with [S#] citations, and how the facts compare>",
  "recommended_actions": ["<short additional step, if any>", ...]
}}"""

# ── Appeal letter ────────────────────────────────────────────────────────

APPEAL_SYSTEM = """You draft appeal letters for a hospital billing office.

Rules:
- Use only the facts and passages in the message. Do not invent dates, amounts, policy numbers, names or clinical details.
- Do not say that any record, image, note or report is enclosed or exists unless the claim facts list it. Where the enclosures belong, write [ENCLOSURES] for the billing office to fill in.
- Quote or cite the specific policy section that supports the appeal, naming the document and section heading in the letter text. Never mention passage ids such as S2 or [S2].
- Write these placeholders literally where the values belong; they are filled in later: {{PATIENT_NAME}}, {{MEMBER_ID}}, {{PROVIDER_NPI}}. Use [DATE] and [SIGNATURE] for the date and signature.
- Professional, concise, one page.
- Reply with one JSON object only."""

APPEAL_USER = """Write {letter_kind} to {payer_name} for claim {claim_id}.

Denial: CARC {carc} — {carc_text}
Procedure: CPT {cpt}, {procedure_text}; date of service {service_date}
Why we believe the denial is wrong (decided by code): {reason}
{guidance}

Claim facts (computed by code):
{facts}

Requirements read from the policy text:
{rules}

Passages you may cite:
{context}

Return JSON with exactly these keys:
{{
  "letter": "<the full letter text>",
  "cited_source_ids": ["S#", ...]
}}
"cited_source_ids" lists the passages the letter relies on."""

# ── Free-text denial reason ──────────────────────────────────────────────

FREE_TEXT_SYSTEM = """You map a payer's free-text denial reason to one standard Claim Adjustment Reason Code (CARC).

Rules:
- Choose ONLY from the candidate codes listed in the message, or "none" if none of them fits.
- Do not use any other code.
- Reply with one JSON object only."""

FREE_TEXT_USER = """Denial reason as written by the payer:
"{text}"

Candidate codes (official descriptions):
{candidates}

Return JSON with exactly these keys:
{{"code": "<one candidate code, or none>", "reason": "<one sentence>"}}"""

# ── Batch triage: manager summary ────────────────────────────────────────

BATCH_SUMMARY_SYSTEM = """You write a short summary of a batch of denied healthcare claims for a billing manager.

Rules:
- The clusters, their ranking and every number were computed by code. Use only the numbers in the message, written exactly as they appear. Do not calculate new numbers (no sums, differences, percentages or averages of your own).
- Expected recovery is an estimate from past recovery rates of similar claims, not a promise. Say so once.
- Mention clusters by their label. Do not mention claim ids.
- A label part that says "mixed" covers several payers, codes or procedures: keep the word "mixed" and do not describe that cluster as belonging to its most common value.
- Plain, short sentences. No bullet lists longer than 5 items.
- Reply with one JSON object only."""

BATCH_SUMMARY_USER = """Batch: {n_claims} denied claims, {total_amount} billed, {expected_recovery} expected recovery in total.
Claims with no recovery estimate (too few similar past claims; counted as $0): {no_estimate}.
Clusters: {k}, ranked by expected recovery (highest first).

{clusters}

Return JSON with exactly this key:
{{
  "summary": "<markdown, 80-180 words: where to start and why, which clusters matter most, anything with no estimate>"
}}"""
