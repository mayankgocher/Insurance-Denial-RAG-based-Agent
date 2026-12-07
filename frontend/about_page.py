"""Page 3: what the system does, the design in a few lines, and the known limitations (from PROGRESS.md)."""

import streamlit as st

ABOUT = """
### What it does
US hospitals bill insurers ("payers"); about one claim in ten comes back denied with a short reason code
(CARC) and no explanation. This system works out **why** a claim was denied, **whether the denial looks
right** under the payer's own published rules, and **what to do**, with citations to the policy text.

- **Denial analysis**: one claim in → verdict, explanation with citations, recovery statistics, actions.
- **Appeal letter**: a draft that cites the policy section, when the denial looks wrong.
- **Batch triage**: many denials in → groups ranked by expected recovery, with a manager summary.

Corpus: Aetna, Cigna and UnitedHealthcare coverage policies and provider manuals, and two chapters of
the Medicare Claims Processing Manual, for knee replacement, hip replacement and lumbar MRI.
The claims are **synthetic** (no real patient data).

### Design: deterministic core, LLM at the edges
| Done by code (testable) | Done by the LLM |
|---|---|
| Denial category from the CARC table | Read retrieved policy text and copy out thresholds, with a quote |
| Which documents to search | Write the explanation with citations |
| Claim facts: days to file, auth number, treatment history | Draft the appeal letter |
| **The verdict**: facts compared with the quoted thresholds | Write the batch summary |
| Recovery statistics ("k of n similar claims") | Map a free-text reason to one of 5 retrieved codes |
| Clustering and ranking | |

The LLM never decides the verdict or produces a number shown as a result. Every threshold it reads must
be backed by a quote found word for word in the cited passage, or it is discarded. When the documents
do not state a rule, the system **abstains** (needs human review) and says what is missing.

Pipeline for one claim: category → facts → hybrid retrieval (filter by payer and document type, dense +
BM25, rerank) → rule extraction (LLM, verified) → verdict (code) → statistics → explanation (LLM,
citations checked) → letter.

### Known limitations
- **Rules the corpus does not state.** Aetna and UnitedHealthcare state no filing limit; UnitedHealthcare's
  knee/hip criteria defer to InterQual (not public); there is no UnitedHealthcare spine policy and no Medicare
  coverage document. These cases go to human review by design.
- **Coordination of benefits** is not modelled: for a secondary claim the filing clock may start at the
  primary payer's response. Plan-level benefit exclusions (CARC 96/204) always need review.
- **Free-text mapping depends on the 5 retrieved candidate codes.** Common words ("plan", "received") can
  crowd the right code out: "received after the filing deadline" does not reach CARC 29, and "without
  the required approval from the plan in advance" gets no prior-auth code (the model then answers "none").
- **The explanation's numbers are checked for origin, not meaning.** The statistics sentence and the
  differences (days past a limit, weeks short of a minimum) are written by code and the model is told to
  reuse them; a number it did not receive is flagged. A received number could still be misused in other
  prose; the statistics panel always shows the computed figure.
- **Line of business is not in the metadata**: a commercial Cigna claim can retrieve the Cigna Medicare
  Advantage manual for appeal steps, so an explanation or letter may cite Medicare Advantage rules.
- **Formal PT "not required"** has no quote for code to check; if the model wrongly says a payer has no
  physical-therapy minimum, the claim is judged on weeks of care alone.
- **Letters for prior-auth and duplicate cases** usually cite no passage (none passes the relevance
  threshold); they argue from the claim facts and the code meaning.
- **Retrieval thresholds are untuned**: a planned evaluation set will tune them (Medicare §70.7 exceptions
  are not retrieved today).
- **Batch clusters follow denial type and cost**, not payer; payers are shown per cluster. Deadline urgency
  is not part of the ranking yet.
- **Recovery statistics are often small samples** (fewer than 20 similar claims) and are labelled so.
- **Demo only**: the API has no authentication or rate limits; LLM output varies slightly between runs.
"""


def render() -> None:
    st.title("About")
    st.markdown(ABOUT)
