# CLAUDE.md — Healthcare Claim Denial Analysis (RAG)

This file is the complete design handoff for this project. The design was worked
out in a long planning conversation; every decision below was agreed with the
user. **Read this whole file before writing any code.** If something here looks
wrong or turns out to be infeasible, follow the deviation rules in §2 — do not
silently "improve" the design.

---

## 0. Who this is for

The user is an M.Sc. Data Science student building this as a **portfolio project
for AI Engineer / GenAI Engineer interviews** (mostly Indian companies, many
serving US healthcare revenue-cycle clients). Consequences:

- **The user must be able to explain every line.** Prefer plain, readable code
  over clever abstractions. Docstrings should say *why*, not just what. No
  LangChain / LlamaIndex or other frameworks unless the user asks — the point
  is to show the pipeline was built and understood, not assembled.
- **Honesty over impressiveness.** Never present a number the system did not
  compute, never claim a rule the corpus does not state, never hide a skipped
  test. Abstaining with a reason is a feature.
- The machine is **Windows, CPU only, 16 GB RAM, no GPU.** Choose small models.
- Another Claude session (the "reviewer") checks each stage by reading the
  files, `PROGRESS.md` and `logs/`. It cannot see your terminal. Write things
  down.

---

## 1. Environment setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv            # Python 3.12.7
Set-ExecutionPolicy -Scope Process Bypass    # only if activation is blocked
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip freeze > requirements.lock.txt
copy .env.example .env            # the user fills in LLM_API_KEY and LLM_MODEL
git init; git add .; git commit -m "stage 0: starter files"
```

If `py -3.12` is not found, ask the user for the path to their Python 3.12
interpreter. `.venv/` and `.env` are git-ignored; never commit them.

---

## 2. Working rules

1. **One stage at a time** (§14). At the end of each stage: run the tests, save
   logs, update `PROGRESS.md`, commit as `stage N: <summary>`, then **stop and
   tell the user**. Do not start the next stage until the user says so.
2. **Logs are raw terminal output, saved to `logs/`.** Check the PowerShell
   version first (`$PSVersionTable.PSVersion`):
   - PowerShell 7+: `python -m pytest -v 2>&1 | Tee-Object -FilePath logs/stage-2-tests.txt`
   - Windows PowerShell 5.1 (its Tee-Object writes UTF-16):
     `python -m pytest -v 2>&1 | Out-File -Encoding utf8 logs/stage-2-tests.txt; Get-Content logs/stage-2-tests.txt`
   Save every test run, every failed command, and every script output that
   supports a claim in `PROGRESS.md`.
3. **Deviations** from this file must be recorded in `PROGRESS.md` with *what*
   changed, *why*, and *evidence* (a log file and line range). Small,
   evidence-backed deviations: do them and record them. Anything that changes a
   design decision in §4–§12 (a different verdict rule, a different store, a
   dropped feature): **ask the user first.**
4. **Never fabricate results.** If a test is skipped or a command could not run,
   say so. If a summary in `PROGRESS.md` disagrees with the log, the log wins.
5. **Do not modify `corpus/`.** Do not hard-code keys. Read config from `.env`.
6. Tests that need the real LLM or the embedding-model download must be marked
   (`@pytest.mark.live`) and skipped by default; everything else runs offline.

### PROGRESS.md entry format (one per stage)

```markdown
## Stage N — <name>
### Built
- path — one line on what it does
### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
### Test results
- X passed, Y skipped (list the skipped ones and why), Z failed
- Full output: logs/stage-N-tests.txt
### Not done / open questions
```

---

## 3. What the product does

US hospitals bill insurers ("payers"); about one claim in ten comes back denied
with a short numeric reason code (CARC) and no explanation. The billing team
must work out why, whether it is worth fighting, and what to do. This system
does that, grounded in the payers' actual published rules.

Three features (use these names everywhere — never "Problem 1/2/3"):

1. **Denial analysis** — one claim in → verdict, plain-language explanation
   with citations to policy documents, recovery statistics from claim history,
   recommended actions.
2. **Appeal letter** — a draft appeal citing the specific policy section, when
   the verdict says the denial is probably wrong.
3. **Batch triage** — many denials in → clusters ranked by expected recovery,
   with a manager-facing summary.

### The core principle: deterministic core, LLM at the edges

| Done in code (deterministic, testable) | Done by the LLM |
|---|---|
| Denial category (CARC lookup) | Read retrieved policy text and **extract** thresholds as JSON |
| Which documents to search (routing table) | Write the explanation, with citations |
| Facts from the claim (days elapsed, auth present, history) | Draft the appeal letter |
| Comparing facts with extracted thresholds → **verdict** | Write the batch manager summary |
| Recovery statistics | Map a free-text denial reason to a CARC code (constrained) |
| Clustering and ranking | |

**The LLM never** classifies the denial category from a known code, produces a
number shown to the user, or decides the verdict. If you find yourself asking
the model for a probability, a rate, a deadline date or a verdict: stop.

---

## 4. Domain primer (enough to build it)

- **837** = the claim the provider sends. **835** = the payer's response
  (remittance). Models: `app/models/edi_837.py`, `app/models/edi_835.py`
  (carried over from the old project; field prefixes `ec_`, `cd_`, `pc_`,
  `pcl_`, `cp_`, `pcla_`).
- **CARC** = denial reason code (e.g. 29 late filing, 197 prior auth missing,
  50 not medically necessary, 16 missing information, 18 duplicate).
  **RARC** = remark code giving detail (e.g. N290 missing rendering provider ID,
  M76 missing diagnosis).
- **Prior authorization** = insurer approval obtained *before* treatment; the
  auth number must appear on the claim (`ec_PriorAuthorization`).
- **Medical necessity** = was the treatment justified? Coverage policies state
  criteria, e.g. weeks of failed conservative (non-surgical) care.
- **Timely filing** = claims must reach the payer within N days of service.
- **Payers in scope:** Aetna, Cigna, UnitedHealthcare (commercial) and
  Medicare Part B. **Procedure families in scope:** knee replacement, hip
  replacement, lumbar MRI. Providers are assumed **participating / in-network**
  (matters for Cigna's filing limit).

---

## 5. Corpus (`corpus/`)

### Files and metadata

Filename convention: `payer__doctype__part.ext`. Map the segments to metadata
(do not rename files):

| Segment | Value → metadata |
|---|---|
| payer | `aetna`→`AETNA`, `cigna`→`CIGNA`, `uhc`→`UHC`, `cms`→`MEDICARE` |
| doctype | `coverage`→`coverage_policy`; `manual`→`payer_manual`, except for `cms` → `cms_manual` |
| part (coverage only) | `knee`→`knee_replacement`, `hip`→`hip_replacement`, `spine-mri`→`lumbar_mri` |
| part (manuals) | a label only (`filing`, `appeals`, `ch01-billing`) — not a procedure |

Every chunk carries: `payer`, `doc_type`, `procedure` (or `"none"`),
`source_file`, `title`, `section`, `page` (PDFs), `chunk_id`.

| File | Notes |
|---|---|
| aetna__coverage__{knee,hip,spine-mri}.html | Aetna Clinical Policy Bulletins 0660, 0287, 0236. HTML. |
| cigna__coverage__{knee,hip,spine-mri}.pdf | eviCore-hosted Cigna guidelines (CMM-311, CMM-313, spine imaging). |
| uhc__coverage__{knee,hip}.pdf | UHC medical policies. **Criteria defer to InterQual (not public).** No UHC spine policy exists in the corpus. |
| aetna__manual.pdf | Aetna office manual. |
| cigna__manual.pdf | Cigna **Medicare Advantage** provider manual. |
| cigna__manual__filing.html, cigna__manual__appeals.html | Cigna commercial filing and appeals pages — the commercial rules live here. |
| uhc__manual.pdf | UHC 2026 administrative guide (large). |
| cms__manual__ch01-billing.pdf, cms__manual__ch29-appeals.pdf | Medicare Claims Processing Manual chapters. |
| carc_denial_categories.json | CARC code → category + official description (+ AI-written `note`). **Not chunked like the others** — see §6. |

### What the corpus does and does not state (verified)

| Rule | Aetna | Cigna | UHC | Medicare |
|---|---|---|---|---|
| Filing deadline | **not stated** | 90 days (participating) | "refer to your Participation Agreement" — **not stated** | 12 months |
| Knee/hip conservative care | ≥12 weeks, ≥half formal PT | ≥3 months provider-directed | **defers to InterQual** | **no coverage document** |
| Lumbar MRI conservative care | 6 weeks | 6 weeks | **no policy** | **no coverage document** |

Where a cell says "not stated", the correct system behaviour is to **abstain**
(`needs_human_review`) and say what is missing — never fill in a remembered
value. The synthetic data was generated so that its ground truth expects exactly
this.

### Parsing rules

- **Aetna HTML bulletins:** keep the *Policy* section and the code-list sections
  (CPT/ICD tables — useful for keyword search). **Drop** *Background* (long
  literature review) and *References*. The knee page alone has ~6,000 words of
  references.
- **All documents:** strip reference/bibliography sections and repeated page
  headers/footers (eviCore PDFs repeat an address line on every page).
- **PDFs:** use PyMuPDF; detect headings from font size/boldness. If a heading
  cannot be determined, cite by page.
- **HTML:** BeautifulSoup; remove `script`, `style`, `nav`, `header`, `footer`.

---

## 6. Lookup tables (`app/core/`)

All deterministic. Unit-test every one.

### 6.1 Denial category

```python
class DenialCategory(str, Enum):
    TIMELY_FILING = "timely_filing"; PRIOR_AUTH = "prior_auth"
    MEDICAL_NECESSITY = "medical_necessity"; MISSING_INFORMATION = "missing_information"
    DUPLICATE = "duplicate"; CODING_ERROR = "coding_error"; NON_COVERED = "non_covered"
    PATIENT_ELIGIBILITY = "patient_eligibility"; CONTRACTUAL = "contractual"; OTHER = "other"
```

Values match the `ground_truth.denial_category` strings in the generated data.

### 6.2 CARC table — built from `corpus/carc_denial_categories.json`

- JSON category → enum: `CODING`→`coding_error`, `COVERAGE_TERMINATED`→`patient_eligibility`,
  all others lowercase of the same name.
- **Override to `contractual`** (the JSON put these under OTHER):
  `41, 42, 45, 131, 139, 147, 222, 271, 281, 308, A2`.
- Unknown code → `other`.
- The `description` field is official X12 wording and may be cited as
  "CARC code list". The `note` field was written by an AI while building the
  JSON: use it as an internal hint at most, **never cite it, never show it as a
  source.**

### 6.3 RARC table (small, hand-written)

| RARC | Meaning | Claim field |
|---|---|---|
| N290 | Missing/incomplete/invalid rendering provider primary identifier | `ec_RendProvNPI` |
| M76 | Missing/incomplete/invalid diagnosis or condition | `ec_PrincipalDiagnosis` |

### 6.4 Procedure table (CPT → family + plain text)

Descriptions are our own wording (CPT descriptors are AMA-copyrighted).

| CPT | Family | Text (used in queries and UI) |
|---|---|---|
| 27447 | knee_replacement | total knee replacement (knee arthroplasty) |
| 27446 | knee_replacement | partial knee replacement (unicompartmental knee arthroplasty) |
| 27130 | hip_replacement | total hip replacement (hip arthroplasty) |
| 27125 | hip_replacement | partial hip replacement (hemiarthroplasty) |
| 27132 | hip_replacement | conversion to total hip replacement |
| 72148 | lumbar_mri | MRI of the lower spine without contrast |
| 72149 | lumbar_mri | MRI of the lower spine with contrast |
| 72158 | lumbar_mri | MRI of the lower spine without and with contrast |
| 99213, 99214 | — | office visit |
| 97110 | — | physical therapy, therapeutic exercise |
| 97140 | — | physical therapy, manual therapy |
| 97161 | — | physical therapy evaluation |
| 20610 | — | major joint injection |
| 80053, 36415, 83036 | — | lab test |

Codes without a family → `procedure = None` → no procedure filter, no coverage
policy search; the output says no coverage policy exists for that service.

Diagnosis families (for the history check, §8): knee `M17.11, M17.12, M17.0`;
hip `M16.11, M16.12, M16.0`; lumbar `M54.50, M54.59, M51.16, M54.16`.

Plain-text diagnosis descriptions for queries: M17.x → "osteoarthritis of the
knee", M16.x → "osteoarthritis of the hip", lumbar codes → "low back pain /
lumbar radiculopathy".

### 6.5 Payer key mapping

`"Aetna"`→`AETNA`, `"Cigna"`→`CIGNA`, `"UnitedHealthcare"`→`UHC`,
`"Medicare Part B"`→`MEDICARE` (names as they appear in claims).

### 6.6 Routing table — category → retrieval tasks

Each task = `(doc_type, query_template)`. **Every category has an entry**, so
nothing falls through. Tasks whose filter matches no documents (e.g.
`cms_manual` on an Aetna claim) simply return nothing and are dropped.

| Category | Tasks |
|---|---|
| timely_filing | payer_manual: FILING · cms_manual: FILING |
| prior_auth | payer_manual: PRIOR_AUTH |
| medical_necessity | coverage_policy: NECESSITY_CRITERIA · payer_manual: APPEAL · cms_manual: APPEAL |
| missing_information | payer_manual: CORRECTED_CLAIM |
| duplicate | payer_manual: DUPLICATE |
| coding_error | payer_manual: CODING |
| non_covered | payer_manual: EXCLUSIONS |
| patient_eligibility | payer_manual: ELIGIBILITY |
| contractual | payer_manual: CONTRACT |
| other | payer_manual: APPEAL |

Query templates (prose for semantic search; `{procedure_text}`,
`{diagnosis_text}` come from §6.4; payer names never go in the text — the payer
is a filter):

```
FILING             "timely filing limit and claim submission deadline, exceptions and delay reason codes"
PRIOR_AUTH         "prior authorization requirements for {procedure_text}, retroactive authorization, resubmitting a claim with the authorization number"
NECESSITY_CRITERIA "medical necessity criteria for {procedure_text} in {diagnosis_text}: required conservative treatment, duration of non-surgical management, physical therapy, imaging findings, documentation"
APPEAL             "how to appeal a denied claim: appeal levels, filing deadline for the appeal, required documentation"
CORRECTED_CLAIM    "submitting a corrected claim for missing or invalid information, claim frequency code"
DUPLICATE          "duplicate claims, replacement and corrected claims, claim frequency codes"
CODING             "modifier use and coding requirements, bundled services"
EXCLUSIONS         "services excluded from coverage, non-covered services"
ELIGIBILITY        "member eligibility verification, coverage termination, billing the correct payer"
CONTRACT           "fee schedule, contracted rates, payment disputes"
```

(Changed after the stage 3 review: timely_filing's `cms_manual` task originally
used a separate FILING_GOOD_CAUSE template. It pulled the Chapter 29 deadlines for
filing *appeals*; FILING on `cms_manual` returns Chapter 1 §70, the 12-month claim
filing limit, and §70.7, its exceptions. FILING_GOOD_CAUSE was removed.)

The **code's own meaning** is not retrieved — it comes straight from the CARC
and RARC tables and is always included in the LLM context, cited as
"CARC/RARC code list".

---

## 7. Retrieval (`app/retrieval/`)

### Ingestion (`scripts/build_index.py`)
1. Parse each corpus file (§5), split into sections by heading.
2. Chunk within sections: target 200–400 words, max ~500; split long sections
   on paragraph boundaries with ~50 words overlap. Never merge across sections.
   Prefix chunk text with its breadcrumb (`Aetna CPB 0660 > Policy > ...`).
3. Embed with `BAAI/bge-small-en-v1.5` (CPU). Store in Chroma (persistent,
   `CHROMA_DIR`), collection `policies`, with the §5 metadata.
4. Separately, index each CARC code description as one chunk in a second
   collection `codes` (`doc_type=code_reference`, `payer=ALL`). This collection
   is **only** used by the free-text path (§10.4).
5. Print and log: chunks per file, words per chunk (min/median/max), files with
   zero detected headings. Save to `logs/`.

### Query (per task)
1. **Filter first, then search** (never search everything and filter after):
   `payer IN (<claim payer>, ALL)`, `doc_type = <task doc_type>`, and for
   `coverage_policy` with a known family: `procedure = <family>`.
2. **Hybrid search** over the filtered subset:
   - Dense: the prose template → top 20.
   - Keyword (BM25, built over the filtered subset at query time — the corpus
     is small): the codes (CPT, CARC, RARC) plus key terms → top 20.
     Exact codes matter: dense embeddings treat 27447 and 27446 as nearly equal.
   - Merge with reciprocal rank fusion → top 20.
3. **Rerank** each task separately against its own query with
   `cross-encoder/ms-marco-MiniLM-L-6-v2`. Scores from different queries are
   not comparable, so never merge tasks before reranking.
4. **Threshold:** drop chunks below a minimum reranker score. Start at a logit
   of 0.0, log all scores, tune later with the eval set. If nothing passes, the
   task returns empty and the output says "no specific guidance found in
   <payer>'s documents" — never pad with weak chunks.
5. **Quota:** keep the top 3 chunks per task.
6. Hand the LLM **labeled sections**, one per task (e.g. `CLINICAL CRITERIA
   (Aetna CPB 0660)`, `APPEAL PROCESS (Aetna office manual)`), each chunk with
   an id `[S1]`, `[S2]`… used for citations.

At this corpus size vector search takes milliseconds; the optimisation that
matters is filtering (correctness) and keeping reranker/LLM input small (cost).
Do not add ANN index tuning.

---

## 8. Deterministic checks (`app/checks/`)

Pipeline order for one claim:

```
1. category  = CARC table                       (code)
2. facts     = the category's check             (code + database)
3. chunks    = retrieval per routing table      (RAG)
4. rules     = Stage-1 LLM extraction → JSON    (LLM, validated)
5. verdict   = compare facts with rules         (code)
6. stats     = recovery statistics              (code + database)
7. text      = Stage-2 LLM explanation          (LLM, cites [S#])
8. letter    = appeal letter, if warranted      (LLM)
```

Only the check for the claim's own category runs. Five categories have checks;
all others → verdict `needs_human_review`.

| Category | Facts gathered (step 2) | Needs from Stage 1 | Verdict (step 5) |
|---|---|---|---|
| timely_filing | `days_to_file = received − service_from`; delay reason code present? | `filing_limit_days` (null if not stated) | limit null → review; delay code present → review (an exception may apply); days > limit → valid_denial; else probable_payer_error |
| prior_auth | auth number present on claim? | — | present → probable_payer_error; absent → valid_denial, with the action "check whether an authorization exists on file; if so, resubmit a corrected claim with the number" |
| medical_necessity | patient history (below) | `min_weeks`, `min_formal_pt_weeks` (nulls if not stated) | no history rows for patient → review; no coverage chunks passed threshold → review; thresholds null → review; criteria met → probable_payer_error; not met → valid_denial |
| duplicate | earlier claim with same subscriber + CPT + service date + rendering NPI, received earlier? claim frequency code | — | found and frequency 1 → valid_denial; frequency 7 (replacement) → probable_payer_error; none found → probable_payer_error |
| missing_information | RARC → field (§6.3); is that field empty? | — | empty → valid_denial (action: corrected claim); populated → probable_payer_error; unknown RARC → review |

**Patient history definition** (must match the generator exactly):
claims for the same `subscriber_id`, with principal diagnosis in the procedure's
diagnosis family, CPT in the conservative-care set
`{97110, 97140, 97161, 20610, 99213, 99214}`, service date before the procedure.
`conservative_weeks = (procedure_date − earliest such date).days // 7`
(0 if none). `formal_pt_weeks` = number of distinct ISO weeks containing a
97110 or 97140 claim.

Every verdict carries a one-line machine-made reason, e.g.
`valid_denial — filed 278 days after service; limit 90 days (Cigna filing page)`.

**Timely-filing caveat:** every timely-filing output adds: "If this claim is
secondary, the filing clock may start from the primary payer's response date
rather than the service date. Verify before writing off." (Coordination of
benefits is deliberately out of scope — see §13.)

---

## 9. Recovery statistics (`app/stats/`)

Computed from the claims table only. A **finished** denial is one with outcome
`recovered` or `written_off` (exclude `pending` and paid claims).
`recovery_rate = recovered / finished` within a cohort.

Fallback chain — use the first level with **at least 8** finished denials:

1. payer + CARC + CPT
2. payer + CARC
3. CARC only
4. none → no estimate ("too few similar claims")

Always return and display the count, never a bare percentage:
`50% (4 of 8 similar claims)`, plus which level was used. Add a
`small_sample` flag when n < 20. The LLM receives these numbers to mention;
it never computes or alters them.

Note: with the default 400-patient dataset, about 60% of results fall in the
small-sample band. The user may regenerate with `--patients 1000`; keep the
thresholds unchanged either way.

---

## 10. LLM layer (`app/llm/`)

- One client for any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`,
  `LLM_MODEL` from `.env`; the user has a Groq key). Use `tenacity` to retry
  only on rate-limit, timeout and connection errors — never on validation or
  auth errors.
- **Redact before every call:** replace subscriber ID, patient names and NPIs
  with placeholders (`{{PATIENT_NAME}}`, `{{MEMBER_ID}}`, `{{PROVIDER_NPI}}`).
  The appeal letter's placeholders are filled back in code after generation.
  The model never needs them, and in production they would be PHI sent to a
  third party.
- Temperature 0 for Stage 1 and the free-text mapping.

### 10.1 Stage 1 — extraction
Input: retrieved sections + the claim facts. Output: **JSON only**, validated
with a Pydantic model; on validation failure retry once, then fall back to
`needs_human_review`. Fields depend on category, e.g.
```json
{"filing_limit_days": 90, "min_weeks": null, "min_formal_pt_weeks": null,
 "criteria_summary": "...", "source_ids": ["S2"]}
```
Every non-null value must cite at least one `source_id`; a value without a
source is treated as null. The prompt must say: return null when the text does
not state the value; do not use outside knowledge.

### 10.2 Stage 2 — explanation
Input: verdict + reason, facts, Stage-1 output, statistics, labeled sections.
Output JSON: `explanation` (markdown, citing `[S#]`), `recommended_actions`
(list). **Validate citations in code:** every `[S#]` must exist in the context;
strip or flag invalid ones. The model explains the verdict it is given; it may
not change it or state numbers that are not in its input.

### 10.3 Appeal letter
Generated when the verdict is `probable_payer_error`, or on request (a UI
button) for `needs_human_review`, marked "verify before sending". Not generated
for `valid_denial` (those get a corrected-claim or write-off recommendation).
Separate call. Must quote/cite the specific policy section; Medicare letters are
"requests for redetermination".

### 10.4 Free-text denial reason (payers that send prose, not codes)
Search the `codes` collection with the text → top 5 candidate CARC codes →
LLM picks one of those candidates or `"none"` (constrained output, validated
against the candidate list) → category from the CARC table (`none` → `other`).
This is the only place the LLM influences the category, and only by choosing
among retrieved official codes.

---

## 11. Batch triage (`app/batch/`)

- Keep **KMeans**. Features: payer, CARC, CPT (categorical) and log claim
  amount (numeric). **`OneHotEncoder(handle_unknown="ignore")` for categoricals,
  `StandardScaler` for the numeric** — the old project label-encoded payers into
  integers, which imposed a false ordering (Aetna=0 "closer" to BCBS=1 than to
  UHC=3). That bug is the reason for this stage; keep a comment explaining it.
- Keep feature weights after encoding: denial code highest, then payer, then
  procedure, then amount (start 3.0 / 2.0 / 1.5 / 1.0).
- Choose k with the elbow method (k from 2 to min(10, n−1)); log the inertia
  curve.
- Label each cluster by its most common payer · CARC · CPT and report purity.
- **Rank clusters by expected recovery** = Σ over claims of (amount × recovery
  rate from §9). Claims with no estimate count as 0 and are flagged.
- LLM writes a short manager summary from the computed numbers only.
- Out of scope (agreed): deadline urgency (later add-on), systemic-vs-individual
  effort scoring, any supervised model.

---

## 12. Data, database, API, frontend

### Data — `app/data/synthetic_generator.py` (already built and tested)
- `python -m app.data.synthetic_generator --patients 400 --out data/synthetic_claims.json`
- ~6,100 claims for 400 patients; deterministic for a given seed. Records:
  `edi_835`, `edi_837`, `was_paid`, `outcome` (`paid` / `recovered` /
  `written_off` / `pending`), `appeal_submitted`, `appeal_outcome`
  (`overturned` / `upheld` / null), and **`ground_truth`** (scenario, category,
  expected verdict, conservative weeks…). `ground_truth` is for evaluation only:
  never store it where the analysis can read it, never use it inside the
  pipeline.
- Verified before handoff: schema-valid against the EDI models, every scenario
  consistent with the claim fields a check reads, history recomputed from claims
  matches ground truth for all 462 procedure claims.

### Database (SQLite, async SQLAlchemy)
A `claims` table with flat fields extracted from the 835/837 (claim id, payer,
insurance type, status, amount, paid, CARC, RARCs, service dates, received
date, CPTs, principal diagnosis, **subscriber_id**, NPIs, prior auth, delay
reason, frequency, place of service) plus `was_paid`, `outcome`,
`appeal_submitted`, `appeal_outcome`, and the raw 835/837 JSON. Index
`subscriber_id`, `payer`, `carc`, `cpt`. `scripts/seed_db.py` loads the
generated file.

### API (FastAPI)
- `GET /health`
- `GET /patients` — id, payer, procedure families with history (for the UI)
- `GET /claims/{claim_id}`, `GET /claims?payer=&carc=&cpt=&denied=`
- `POST /analysis/claim` — body: a claim id, or raw 835+837 → full analysis
- `POST /analysis/build` — body: patient id or `new`, payer, CPT, CARC, extras
  (dates, auth number, RARC, frequency) → builds a claim, then analyses it
- `POST /analysis/free-text` — payer, CPT, free-text reason
- `POST /analysis/appeal-letter`
- `POST /batch/triage` — claim ids, or `{"sample": 100}`
- `GET /stats/recovery?payer=&carc=&cpt=`
- `GET /examples` — curated example claims (see below)

### Frontend (Streamlit, calls the API)
**Page 1 — Analyze a denial**, two tabs:
- *Build a claim:* dropdowns for **Patient** (existing patients labelled
  `MBR… · payer · history`, plus "New patient"), **Payer** (locked to the
  patient's payer for existing patients; free for new), **Procedure code**
  (grouped by family as in §6.4, labels `27447 · Total knee replacement`), and
  **Denial code** (the 10 codes present in the data with plain labels, plus
  "Other code…" opening a searchable box over the full CARC list). Extra inputs
  appear per code, pre-filled with defaults: 29 → service date, received date,
  delay reason; 197 → auth number on claim?; 16 → RARC; 18 → replacement claim?;
  50 → nothing (history looked up). A **Randomize** button fills all four.
  A new patient keeps statistics but has no history (medical necessity →
  review).
- *Example cases:* one-click curated cases, chosen from the data by
  `ground_truth` by `scripts/pick_examples.py` and saved to
  `data/examples.json`. Each entry is **either an existing denied claim id or a
  build spec** for `/analysis/build` (patient, payer, CPT, CARC, extras).
  Cases: an Aetna and a Cigna knee/hip patient from the gap (≥13 weeks care,
  <6 weeks formal PT — Cigna's rule passes, Aetna's fails). The Aetna one is an
  existing CARC 50 denial; **the Cigna one must be a build spec** (Cigna gap
  patient + their surgery CPT + CARC 50), because in the data Cigna paid those
  claims — consistent with its own rule. Expected: Aetna → valid_denial,
  Cigna → probable_payer_error, same clinical history pattern. Also: auth on
  claim but denied, a UHC medical-necessity denial (criteria not in corpus), a
  Medicare late filing, a Cigna on-time claim denied for late filing, an exact
  duplicate vs a duplicate flag with no prior claim, a missing field, a plan
  exclusion. Counts verified in the 400-patient dataset: each has ≥3 candidates
  except the Aetna gap denial (3) — pick deterministically (first by claim id).
- Output: verdict badge + one-line reason; explanation with clickable citations
  that expand the exact retrieved passage; statistics as "k of n" with level and
  small-sample label; recommended actions; appeal letter with copy/download.

**Page 2 — Batch triage:** upload or "Load sample batch" → manager summary,
ranked cluster table (label, count, dollars, expected recovery), drill into a
cluster, click a claim to open it on page 1.

**Page 3 — How it works:** pipeline diagram and, later, evaluation results.

---

## 13. Deliberately out of scope (say so in outputs and README)

- **Coordination of benefits** (primary/secondary payer): not modelled; the
  timely-filing caveat in §8 flags it.
- **Plan-level benefit coverage** (CARC 96/204): member plan documents are not
  public and claims do not identify the plan → always `needs_human_review` with
  "check the member's benefit document or run an eligibility inquiry".
- **Payers/procedures outside the corpus:** abstain on the clinical part,
  answer the administrative part where documents exist.
- Deadline urgency in triage (planned add-on), supervised ML models, real PHI.

---

## 14. Build stages and acceptance criteria

Stop after each stage (§2).

**Stage 0 — Setup.** venv, install, lock file, `.env`, git init, run the
generator, confirm it reproduces ~6,100 claims. Log the output.

**Stage 1 — Foundation.** `app/core/` (config via pydantic-settings, enums,
all §6 tables and templates), database models, `scripts/seed_db.py`, the claim
builder used by `/analysis/build`.
*Accept:* table unit tests (overrides applied, every category routed, unknown
code → other, codes without a family → None); seeding loads every generated
claim; a history query for one patient returns their visits.

**Stage 2 — Checks and statistics.** `app/checks/`, `app/stats/`.
*Accept:* for the three checks that need no LLM (prior_auth, duplicate,
missing_information), verdicts match `ground_truth.expected_verdict` on
**100%** of generated denials in those categories — report the confusion
counts. Timely filing and medical necessity tested with hand-supplied
thresholds. Statistics: fallback levels, the 8-claim minimum, pending
exclusion, small-sample flag.

**Stage 3 — Ingestion and retrieval.** Parsers, chunker, Chroma index, BM25,
fusion, reranker, threshold, quotas.
*Accept:* offline tests on a tiny fixture corpus; a live script
(`scripts/inspect_retrieval.py`) that, for each example case, prints the
filters, top chunks and scores per task → `logs/stage-3-retrieval.txt`. The
reviewer will read that log; make it readable. Confirm: no chunk ever crosses
payers; Aetna Background/References absent from the index.

**Stage 4 — LLM layer.** Client, redaction, Stage 1, Stage 2, citation
validation, appeal letter, free-text mapping.
*Accept:* offline tests with a mocked client (validation failure → retry →
review; uncited value → null; invalid citation stripped; redaction removes all
identifiers). A live smoke script runs the example cases and saves prompts
(redacted) and responses to `logs/stage-4-live.txt`.

**Stage 5 — Analysis pipeline and API.** Wire §8 steps 1–8, all endpoints.
*Accept:* end-to-end on every example case; on a random sample of 40 generated
denials, report verdict agreement with ground truth per category, plus latency
and token usage. Disagreements listed with reasons.

**Stage 6 — Batch triage.** §11.
*Accept:* tests that the encoding is one-hot (no integer-coded categories),
elbow log, ranking by expected recovery.

**Stage 7 — Frontend.** §12 pages.

**Stage 8 — README and deployment.** Problem statement in plain words,
architecture diagram, design decisions and their reasons (this file is the
source), corpus coverage table (§5), evaluation results, scope limits (§13),
screenshots, how to run. Deployment target: Hugging Face Spaces (one Docker
container for API + Streamlit).

**Later (separate decision):** a hand-written retrieval eval set (~50 question →
expected document/section pairs) reporting recall@5 and MRR, and threshold
tuning from it.
