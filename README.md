# Healthcare Claim Denial Analysis (RAG)

When a US insurer denies a hospital claim, it sends back a numeric reason code and no explanation.
This system takes one denied claim and says whether it is a **valid denial**, a **probable payer
error**, or something that **needs human review**. It explains why, citing the exact passages of the
payer's published policy, and drafts an appeal letter when the denial looks wrong.

The key idea is a **deterministic core with the LLM at the edges**. Code decides the denial
category, the facts, the verdict and every number shown to the user. The LLM only reads retrieved
policy text (RAG over real Aetna, Cigna, UnitedHealthcare and Medicare documents), extracts
thresholds with a verbatim quote, and writes the prose.

**Results:** 10/10 curated example cases and 39/40 random denials match the expected verdict. The
one miss was a safe abstention. 0 of 9 checked explanations contain a number the system did not
compute. Sources are in [Results](#results).

<!-- Screenshots: add the images to docs/screenshots/ and uncomment.
![Single claim result: verdict badge, reason, statistics](docs/screenshots/claim-result.png)
![Citation popover showing the retrieved policy passage](docs/screenshots/citation-popover.png)
![Batch triage: clusters ranked by expected recovery](docs/screenshots/batch-triage.png)
-->

---

## Architecture

### One claim

```mermaid
flowchart LR
    A[Denied claim<br/>835 + 837] --> B[1 Category<br/>CARC table]
    B --> C[2 Facts<br/>claim + patient history]
    B --> D[3 Retrieval<br/>routing table → hybrid search]
    D --> E[4 Extraction<br/>LLM: thresholds + quotes]
    C --> F[5 Verdict<br/>code compares facts with rules]
    E --> F
    F --> G[6 Recovery statistics<br/>code, from claim history]
    G --> H[7 Explanation<br/>LLM, cites S#]
    H --> I[8 Appeal letter<br/>LLM, if payer error]

    classDef code fill:#e3f2e1,stroke:#2e7d32;
    classDef llm fill:#fdecea,stroke:#c62828;
    classDef rag fill:#e3eefa,stroke:#1565c0;
    class B,C,F,G code;
    class E,H,I llm;
    class D rag;
```

Green steps are plain code, blue is retrieval and red is the LLM. The verdict (step 5) never
depends on LLM prose. It depends only on numbers that the LLM extracted *and* that code verified
against a verbatim quote.

### Batch triage

```mermaid
flowchart LR
    A[Many denied claims] --> B[Recovery estimate per claim<br/>code, §9 fallback tiers]
    A --> C[Encode: one-hot payer, CARC, CPT<br/>+ scaled log amount, weighted]
    C --> D[KMeans, k = 2..10<br/>elbow picks k]
    D --> E[Clusters ranked by<br/>Σ amount × recovery rate]
    B --> E
    E --> F[Manager summary<br/>1 LLM call, numbers from code]
```

---

## How it works

**Five checks, three verdicts.** The claim's CARC code picks its category (a lookup table, not the
LLM). Each of the five checks below runs only for its own category. Every other category goes
straight to `needs_human_review`.

| Category | Facts gathered by code | Verdict rule |
|---|---|---|
| Timely filing (CARC 29) | days from service to receipt; delay reason code | over the payer's stated limit → valid; within it → payer error; limit not stated or delay code present → review |
| Prior authorization (197) | is an auth number on the claim? | present → payer error; absent → valid, with "check for an auth on file" |
| Medical necessity (50) | weeks of conservative care and of formal PT, from the patient's earlier claims | compared with the policy's minimums; no history, no policy passage or no stated minimum → review |
| Duplicate (18) | an earlier identical claim? claim frequency code | prior claim with frequency 1 → valid; replacement (7) or no prior claim → payer error |
| Missing information (16) | is the field named by the RARC (N290, M76) empty? | empty → valid (send a corrected claim); filled → payer error |

Abstaining is a feature. Aetna and UHC publish no filing limit, and UHC's knee/hip criteria defer
to the non-public InterQual. In those cases the system says what is missing and does not fill in a
remembered value.

**Hybrid retrieval.** A routing table maps the category to retrieval tasks, each a document type
plus a query template. For each task:
1. Filter on metadata first: the claim's payer, the document type and the procedure family.
2. Run dense search (`bge-small-en-v1.5`) and BM25 (exact codes such as 27447 vs 27446 matter),
   each taking the top 20.
3. Merge the two lists with reciprocal rank fusion.
4. Rerank with a cross-encoder (`ms-marco-MiniLM-L-6-v2`), drop chunks below a score threshold and
   keep at most 3.
5. Pass the surviving chunks to the LLM in labelled sections with ids `[S1]`, `[S2]`…

**What the LLM may and may not do.**
- **May:** extract a threshold as JSON with the passage id and a verbatim quote. Code accepts the
  value only if the quote is found in that passage and contains the number. Otherwise the value
  becomes null and the claim goes to review.
- **May:** write the explanation and the appeal letter, citing `[S#]`.
- **Code checks every reply:** invalid citations are stripped; any number in the text that is not
  in the input is flagged.
- **Code supplies the hard parts:** the recovery-rate sentence and the differences ("filed 35 days
  after the filing limit") are computed in code and passed in.
- **May not:** decide the category from a known code, the verdict, or any number shown to the user.
- **Redaction:** member IDs, names and NPIs become placeholders (`{{MEMBER_ID}}`…) before every
  call and are filled back in afterwards.

**Recovery statistics.** These answer "how often was a similar denial paid after appeal?" The
estimate comes from the first cohort with at least 8 finished denials, trying in order:
1. payer + CARC + CPT
2. payer + CARC
3. CARC only

If no cohort qualifies, there is no estimate. The result is always shown as "k of n" with the
cohort level used, and flagged as a small sample when n < 20.

**Batch triage.**
- **Encoding:** KMeans over one-hot payer, CARC and CPT plus standard-scaled log amount, weighted
  CARC 3 · payer 2 · CPT 1.5 · amount 1. The original prototype label-encoded payers as integers,
  which made some payers look "closer" than others.
- **Choosing k:** the elbow of the inertia curve over k = 2…10.
- **Ranking:** clusters are ranked by expected recovery (Σ amount × recovery rate).
- **Labels:** each cluster gets a payer breakdown, and "mixed" labels when under half the cluster
  shares a value.

---

## Results

All numbers come from saved logs. The **Source** column gives the file and line.

| What was measured | Result | Source |
|---|---|---|
| Synthetic dataset | 6,095 claims, 400 patients, 878 denied | `logs/stage-0-generator.txt` l.2–4 |
| Deterministic checks vs ground truth, all 878 denials | 878/878. prior_auth 150/150, duplicate 155/155, missing_information 161/161 (no LLM); timely_filing 219/219 and medical_necessity 80/80 with hand-supplied thresholds | `logs/stage-2-checks-eval.txt` l.1–51 |
| Policy index | 3,317 chunks from 15 documents (median 102 words) + 407 CARC code chunks | `logs/stage-3-heading-fix-build-index.txt` l.42, 45 |
| Payer isolation | 260 reranked candidates checked, none from another payer | `logs/stage-3-review-fixes-retrieval.txt` l.465 |
| End to end, 10 curated example cases | **10/10** (after the quote fix; 9/10 before) | `logs/stage-5-quote-fix-examples.txt` l.21–28; before: `logs/stage-5-eval.txt` l.82 |
| End to end, 40 random denials | **39/40** (the miss is explained below) | `logs/stage-5-eval.txt` l.89–99, miss l.61–67 |
| Unsupported numbers in explanations | **0** in 9 explanations (UI smoke run) | `logs/stage-7-review-fixes-smoke.txt` l.125 |
| Offline test suite | 340 passed, 1 deselected (the live LLM test) | `logs/stage-7-review-fixes-tests.txt` (last line) |

**The miss.** For a lumbar MRI denial (SYN-26-003841), the LLM extracted "6 weeks" correctly. It
shortened its quote with "...", so the quote check rejected the value and the claim went to
`needs_human_review` instead of `valid_denial`. The error was in the safe direction: it abstained
and did not give a wrong answer. The Medicare example missed for the same reason.

After that run, the quote check was changed to accept a quote shortened with "...". Each piece must
be at least 3 words, the pieces must appear in order, and the number must sit inside one piece. The
example set was rerun (10/10). **The 40-claim sample was not rerun after this fix.**

**Cost and speed per claim** (Groq, `openai/gpt-oss-120b`; facts and statistics take at most 0.1 s, so the time is retrieval and the LLM):

| Run | Latency mean / median / p90 / max | Tokens per claim (mean) | LLM calls, failures | Source |
|---|---|---|---|---|
| 40 random denials | 7.1 / 6.2 / 11.7 / 18.4 s | 2,297 | 56 calls, 0 failed | `logs/stage-5-eval.txt` l.101–103 |
| 10 example cases | 12.2 / 7.9 / 16.8 / 34.5 s | 5,102 | 21 calls, 0 failed | `logs/stage-5-quote-fix-examples.txt` l.30–32 |

The example cases cost more because they are chosen to be hard: more extraction, and appeal
letters.

**Batch triage (100 stored denials, seed 2026):**

| Measure | Value | Source |
|---|---|---|
| Elbow curve, k = 2…10 | inertia 1,095.5 → 377.2; **k = 5 chosen** | `logs/stage-6-triage.txt` l.7–15 |
| Billed / expected recovery | $657,885 / $181,075 (0 claims without an estimate) | l.20 |
| Top cluster | CARC 197 prior auth, 16 claims, $103,900 expected | l.22–23 |
| Time and LLM use | 5.7 s for the whole batch, 1 LLM call (802 prompt + 1,014 completion tokens) | l.79 |

The five clusters follow the denial code (197, 50, 18, 16, 29). Four of them are 100% one CARC; the duplicate cluster is 71% CARC 18 (purity lines l.24–64).

---

## Design decisions

- **The LLM never decides the verdict.** Code compares facts with extracted thresholds. A verdict
  must be reproducible and testable, and 100% agreement on the deterministic checks is only
  possible because of this.
- **Every extracted value needs a verbatim quote that code checks.** Values without one become
  null. This stops the model from "remembering" a filing limit a payer never published.
- **Abstaining is a valid output.** When the corpus does not state a rule, the system says so. A
  confident wrong answer about money is worse than "needs human review".
- **Filter before searching, and rerank each task separately.** Payer and procedure are hard
  metadata filters, so an Aetna claim can never cite a Cigna rule. Cross-encoder scores from
  different queries are not comparable.
- **Hybrid dense + BM25 retrieval.** Embeddings treat CPT 27447 and 27446 as almost identical;
  keyword search keeps exact codes.
- **Statistics are always "k of n" with a minimum cohort of 8.** A bare "50%" from 2 claims is
  misleading. The fallback tiers trade specificity for sample size, openly.
- **One-hot encoding for clustering.** Integer-coded payers put a false order on categories; this
  was the bug in the original prototype.
- **No LangChain or LlamaIndex.** Every step of the pipeline is plain Python that can be read and
  explained line by line.

---

## Known limitations

- **Corpus coverage:**
  - Aetna and UHC publish no filing limit. UHC knee/hip criteria defer to InterQual, which is not
    public. There is no UHC spine policy and no Medicare coverage document. All of these go to
    review.
  - The documents are not tagged commercial vs Medicare Advantage, so Cigna's Medicare Advantage
    manual can be retrieved for a commercial claim.
- **Retrieval thresholds are untuned.** The reranker cut-off is a starting value. For example,
  Medicare's filing exceptions section (§70.7) is not retrieved. A hand-labelled retrieval eval set
  is planned.
- **Free-text reasons depend on 5 retrieved candidate codes.** "Received after the filing deadline"
  never retrieves CARC 29, so it cannot be mapped.
- **Out of scope:**
  - Coordination of benefits: timely-filing outputs carry a caveat about secondary claims.
  - Plan-level exclusions (CARC 96/204): always go to review.
  - Deadline urgency in triage.
- **Appeal letters:**
  - Prior-auth and duplicate letters argue from claim facts and cite no policy passage.
  - When the policy states no formal-PT requirement, that answer has no quote to check.
- **Evaluation:**
  - The data are synthetic, and small cohorts often get the small-sample flag.
  - LLM wording varies between runs; verdicts, facts and statistics do not.
- **Not production-ready:** the API has no authentication.

---

## Tech stack

| Area | Tools |
|---|---|
| API and data | Python 3.12, FastAPI, Pydantic v2, pydantic-settings, async SQLAlchemy + SQLite |
| Retrieval | ChromaDB, sentence-transformers (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), rank-bm25 |
| Parsing | PyMuPDF (PDF headings from font size/weight), BeautifulSoup + lxml |
| LLM | `openai` client for any OpenAI-compatible endpoint (developed on Groq, `openai/gpt-oss-120b`), tenacity retries |
| Triage | scikit-learn (KMeans, OneHotEncoder, StandardScaler), pandas, NumPy |
| Frontend | Streamlit (calls the API through httpx), Altair |
| Tests | pytest, pytest-asyncio, Streamlit AppTest |

Everything runs on a CPU-only Windows laptop with 16 GB RAM.

---

## Setup and run (Windows PowerShell)

**1. Environment** (Python 3.12):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.lock.txt` has the exact versions used.

**2. Configuration.** Copy the template and fill in `LLM_API_KEY` and `LLM_MODEL`. Any
OpenAI-compatible endpoint works; the default `LLM_BASE_URL` is Groq.

```powershell
copy .env.example .env
```

`.env` is git-ignored. **Never commit it.** The key is read only from `.env`, and the scripts that
call the LLM check that it does not appear in any log they write.

**3. Models, data, database, index.** Run these in order.

Download the embedding model and reranker (about 226 MB in total; `logs/stage-3-model-download.txt` l.37, 99):

```powershell
python -m scripts.download_models
```

Generate the synthetic claims (about 6,100 claims; deterministic):

```powershell
python -m app.data.synthetic_generator --patients 400 --out data/synthetic_claims.json
```

Load the claims into SQLite (`denials.db`):

```powershell
python -m scripts.seed_db
```

Parse, chunk and embed the corpus into `chroma_db/` (about 5 minutes on CPU):

```powershell
python -m scripts.build_index
```

Choose the curated example cases (written to `data/examples.json`):

```powershell
python -m scripts.pick_examples
```

**4. Tests.** The offline suite needs no API key or network. Run the offline tests:

```powershell
python -m pytest
```

Run the live tests (real LLM and model downloads):

```powershell
python -m pytest -m live
```

**5. Run the app.** Use two terminals. Start the API in the first:

```powershell
uvicorn app.api.main:app --port 8000
```

Start the frontend in the second:

```powershell
streamlit run frontend/streamlit_app.py
```

**Re-running the evaluations** (needs the API key):

```powershell
python -m scripts.eval_pipeline --out logs/my-eval.txt
```

```powershell
python -m scripts.triage_batch
```

### About the corpus

`corpus/` holds public documents downloaded from the payers' and CMS's own websites, used
unchanged:

| Payer | Documents |
|---|---|
| Aetna | Clinical Policy Bulletins *Knee Arthroplasty* (0660), *Hip Arthroplasty* (0287), *MRI and CT of the Spine* (0236); Aetna office manual |
| Cigna | eviCore-hosted guidelines *CMM-311 Knee Replacement*, *CMM-313 Hip Replacement*, *Spine Imaging Guidelines*; *2025 Cigna Healthcare Medicare Advantage Participating Provider Manual*; the cigna.com provider pages *Submit and Pay Claims* and *Appeals and Disputes* |
| UnitedHealthcare | Medical policies *Surgery of the Knee* and *Surgery of the Hip* (Commercial and Individual Exchange); *2026 Care Provider Administrative Guide* |
| Medicare (CMS) | *Medicare Claims Processing Manual*, Chapter 1 (General Billing) and Chapter 29 (Appeals) |

`carc_denial_categories.json` maps the X12 CARC codes to categories, with their official
descriptions. Its `note` field was written with an AI and is never cited.

What the documents do and do not state:

| Rule | Aetna | Cigna | UHC | Medicare |
|---|---|---|---|---|
| Filing deadline | not stated | 90 days (participating) | not stated (contract) | 12 months |
| Knee/hip conservative care | ≥12 weeks, ≥half formal PT | ≥3 months | defers to InterQual | no coverage document |
| Lumbar MRI conservative care | 6 weeks | 6 weeks | no policy | no coverage document |

---

## Project structure

```
app/
  core/        lookup tables: CARC, RARC, procedures, payers, routing; config; claim builder
  db/          SQLite models, seeding, history and cohort queries
  checks/      the five deterministic checks and the verdict runner
  stats/       recovery statistics with fallback tiers
  retrieval/   HTML/PDF parsing, section detection, chunking, Chroma index, hybrid search + rerank
  llm/         client, redaction, prompts, extraction, explanation, appeal letter,
               free-text mapping, grounding checks (quotes, citations, numbers)
  analysis/    the 8-step pipeline for one claim
  batch/       clustering, ranking, manager summary
  api/         FastAPI endpoints
  data/        synthetic claim generator
  models/      EDI 835/837 Pydantic models
  eval/        check evaluation against ground truth
frontend/      Streamlit pages: analyze a claim, batch triage, about
scripts/       index build, seeding, evaluation, inspection and smoke scripts
tests/         offline tests (live ones marked and skipped by default)
corpus/        the payer and CMS documents (read-only)
logs/          raw output of every test run and evaluation cited above
CLAUDE.md      the full design specification
PROGRESS.md    build log per stage, with deviations and evidence
```

---

## Data note

**All claim data is synthetic.** It is generated by `app/data/synthetic_generator.py`, with
invented member IDs, names and NPIs. No real patient information (PHI) is used anywhere. Each
generated record has a `ground_truth` field for evaluation only; the pipeline never reads it. The
redaction step before every LLM call exists because, in production, this would be PHI sent to a
third party.
