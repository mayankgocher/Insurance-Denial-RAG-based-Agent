# PROGRESS

Stage log for this project. Format and rules: see CLAUDE.md §2.
Newest stage at the bottom.

---

## Handoff — starter files (written by the planning session, before stage 0)

### Built
- `CLAUDE.md` — full design handoff
- `corpus/` — 15 policy documents + `carc_denial_categories.json` (do not modify)
- `app/models/edi_835.py`, `app/models/edi_837.py` — claim schemas, carried over from the old project
- `app/data/synthetic_generator.py` — tested data generator (see CLAUDE.md §12)
- `requirements.txt`, `.env.example`, `.gitignore`

### Verified before handoff
- Generator: 6,095 claims / 400 patients with seed 42; identical output across runs.
- All claims validate against the EDI models.
- Every denial scenario is consistent with the claim fields its check reads
  (auth present/absent, filing lag vs limit, delay codes, RARC field empty/populated,
  duplicate prior claim present/absent).
- Treatment history recomputed from claims alone matches `ground_truth` for all 462
  procedure claims.
- Loaded into a fresh SQLite table with a `subscriber_id` column: all 400 patients present,
  a patient-history query returns the expected visits.
- Every example case listed in CLAUDE.md §12 has candidates in the data
  (Cigna gap case is a build spec by design).

### Not done / open questions
- Whether to regenerate with `--patients 1000` for larger statistics cohorts (user's choice).
- Retrieval eval set: deferred to a later stage.

---

## Stage 0 — Environment setup

Shell: Windows PowerShell 5.1.26100, so logs are written with
`Out-File -Encoding utf8` (CLAUDE.md §2).

### Built
- `.venv/` (git-ignored) — Python 3.12.7 virtual environment (`logs/stage-0-venv.txt`)
- `requirements.lock.txt` — `pip freeze` of the installed environment, 133 packages (written without a BOM so pip reads it cleanly)
- `.env` (git-ignored) — copied from `.env.example`; `LLM_API_KEY` and `LLM_MODEL` left empty for the user to fill in
- `data/synthetic_claims.json` (git-ignored, rebuilt by the generator) — 6,095 claims, 400 patients

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| Skipped `git init` and the initial commit | Repo already existed with two commits; user asked to skip | `git log`: `16fc1a1`, `5d26671` |
| Venv created with `"C:\Program Files\Python312\python.exe" -m venv` rather than `py -3.12 -m venv` | Same interpreter (`py -0p` lists 3.12 at that path; 3.13 and 3.14 also installed, 3.14 is the default); calling it by full path avoids picking the wrong one | `logs/stage-0-venv.txt` (Python 3.12.7) |

### Test results
- No test suite exists yet (stage 0 has no code). Checks run instead:
  - `pip install -r requirements.txt`: exit 0 — `logs/stage-0-pip-install.txt` (last lines)
  - Import check of torch, pymupdf (`fitz`), chromadb, sentence-transformers, scikit-learn, fastapi, streamlit, openai, rank_bm25, bs4, lxml: all OK; torch is `2.15.0+cpu`, CUDA unavailable as expected — `logs/stage-0-import-check.txt`
  - Generator (`--patients 400`): 6,095 claims, 878 denied (14.4%), expected verdicts 473 valid_denial / 109 probable_payer_error / 296 needs_human_review — `logs/stage-0-generator.txt`
  - Determinism: a second run gives a byte-identical file (same SHA-256) — `logs/stage-0-determinism.txt`

### Not done / open questions
- `LLM_API_KEY` / `LLM_MODEL` in `.env`: user to fill in.
- `import fitz` prints a FutureWarning (PyMuPDF 2.2 deprecates the `fitz` name). Stage 3 parsers should use `import pymupdf`.
- The embedding/reranker model downloads have not happened yet; they will happen on first use in stage 3.

---

## Stage 1 — Foundation

### Built
- `app/core/config.py` — pydantic-settings `Settings` read from `.env`; empty LLM defaults so offline code runs without a key
- `app/core/enums.py` — `DenialCategory`, `Verdict`, `Payer`, `DocType`, `ProcedureFamily`
- `app/core/carc.py` — CARC table from `corpus/carc_denial_categories.json`: JSON→enum mapping, the 11 `contractual` overrides, unknown code → `other`, code normalisation (`"029"`→`29`, `"a2"`→`A2`). The AI-written `note` is kept only as `internal_note` and is excluded from `citable_text()`
- `app/core/rarc.py` — RARC table (N290 → `ec_RendProvNPI`, M76 → `ec_PrincipalDiagnosis`), remark-string splitter
- `app/core/procedures.py` — CPT → family + our own plain text, diagnosis families and text, conservative-care and formal-PT CPT sets
- `app/core/payers.py` — payer name → key (case-insensitive; unknown payer → None)
- `app/core/routing.py` — the 11 query templates and the category → (doc_type, template) routing table; `render_query`
- `app/core/claim_builder.py` — `BuildSpec` → schema-valid 835 + 837 for `/analysis/build`; pure function, deterministic claim id `BLD-…`; defaults taken from the patient's own record (see below)
- `app/db/models.py` — `claims` table (flat columns + raw 835/837 JSON; indexes on subscriber_id, payer, carc, cpt). **No ground_truth column**
- `app/db/extract.py` — 835/837 → row values (validates against the EDI models; `""` → NULL; main CARC = largest adjustment)
- `app/db/queries.py` — `get_claim`, `get_patient_claims`, `get_conservative_history` (§8 definition), `load_patient_context` (for the builder), `find_claims`
- `app/db/session.py`, `app/db/seed.py` — async engine/session, table creation, batch insert
- `scripts/seed_db.py` — loads `data/synthetic_claims.json` into `DATABASE_URL`, prints counts, fails if row count ≠ record count
- `scripts/show_history.py` — prints one patient's claims and the conservative-care history the medical-necessity check will see
- `pytest.ini` — `live` marker, skipped by default (`-m "not live"`); asyncio auto mode
- `tests/test_tables.py`, `tests/test_db.py`, `tests/test_claim_builder.py`, `tests/conftest.py` (dataset generated in-process with seed 42, seeded into a temp SQLite file)

Builder defaults: service date = the patient's existing claim for that procedure (else one week after the last related conservative visit, else 2026-10-01). Diagnosis = the patient's latest diagnosis in the family. Received date = service + 14 days. Authorization is assumed present for a commercial-payer procedure denied for another reason and absent otherwise. Every default used is listed in `BuiltClaim.notes` so the UI can show it.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| `requirements.txt`: `sqlalchemy>=2.0` → `sqlalchemy[asyncio]>=2.0`; lock file gains `greenlet==3.5.6` | SQLAlchemy 2.1.9 no longer installs `greenlet`, which its asyncio extension needs; the first test run failed at import | `logs/stage-1-tests-run1.txt` line 17; install `logs/stage-1-pip-greenlet.txt` |
| Builder extra `blank_rarc_field` (default true) for CARC 16, in addition to the RARC | With only a RARC, a built claim would always have the field populated, so a "missing field" case could never be built. Default = the field is empty, which is what the denial claims | `tests/test_claim_builder.py::test_missing_information_blanks_the_rarc_field` |
| Added `scripts/show_history.py` (not in §14) | Gives the reviewer readable evidence for the history-query acceptance check | `logs/stage-1-history-query.txt` |

### Test results
- **89 passed, 0 skipped, 0 failed** — `logs/stage-1-tests.txt`
- Earlier runs, kept as evidence:
  - run 1: collection error, `greenlet` missing — `logs/stage-1-tests-run1.txt`
  - run 2: 88 passed, 1 failed (`test_cigna_gap_build_spec_sees_the_patients_real_history`, lines 135–142). The bug was in the test. The chosen Cigna gap procedure claim had its diagnosis blanked by an M76 denial, so the builder (correctly) took the diagnosis from the patient's visits, but the test compared against the blank field. The assertion now checks that the built diagnosis is one of the patient's visit diagnoses — `logs/stage-1-tests-run2.txt`
- Acceptance checks:
  - Overrides applied: all 11 codes are `OTHER` in the JSON and `contractual` in the table (`test_contractual_overrides_applied`)
  - Every category routed, and the table equals §6.6 exactly (`test_every_category_is_routed`, `test_routing_table_matches_claude_md`)
  - Unknown code → other (`test_unknown_code_is_other`, 5 cases)
  - Codes without a family → None (`test_codes_without_family_are_none`, 9 codes, plus unknown CPT)
  - Seeding loads every generated claim: 6,095 rows, 400 patients, 878 denied, the same id set as the file (`test_seeding_loads_every_generated_claim`). Real database: `logs/stage-1-seed.txt`
  - History query for one patient returns their visits (`test_history_query_for_one_patient_returns_their_visits`). Real database, patient MBR100000000: 11 knee visits, routine E78.5 claims excluded, 13 weeks / 6 formal-PT weeks = ground truth — `logs/stage-1-history-query.txt`
- Extra checks beyond the acceptance list:
  - CARC table reproduces `ground_truth.denial_category` for all 878 generated denials
  - History query rows reproduce `conservative_weeks` and `formal_pt_weeks` for all 462 procedure claims
  - Code tables equal the generator's own constants
  - `ground_truth` is not stored in any column or in the raw JSON

### Not done / open questions
- The week arithmetic (`conservative_weeks`, `formal_pt_weeks`) and the verdicts are stage 2. The tests recompute weeks only to prove the query returns the right rows.
- `GET /patients` needs a "procedure families with history" summary per patient. The query will be written with the API in stage 5.
- The builder requires one of the four in-corpus payers. Raw claims from other payers are still accepted by `extract.claim_row` (payer key = NULL).

---

## Stage 1 — Review fixes

**Finding (from review):** the builder set `received = service + 14 days`. When a build reuses a stored claim's service date (the "anchor"), that stored claim was often received on or after the built claim's date. The stage-2 duplicate check looks for an earlier claim *received earlier*, so it would miss the original and wrongly return `probable_payer_error` for a CARC-18 build.

### Built
- `app/core/claim_builder.py`:
  - `PastClaim` gains `received_date`.
  - New `_default_received_date`: when the build's service date equals the anchor's and no received date is given, received = the later of (service + 14) and (anchor received + 30). The default used is recorded in `notes`.
  - `_anchor_claim` breaks ties on the same service date by the latest received date, so a stored duplicate copy (same date, received later than its original) becomes the anchor and the build lands after both.
- `app/db/queries.py` — `load_patient_context` loads `received_date`.
- `tests/test_claim_builder.py`:
  - `test_received_date_follows_the_anchor_claim` (unit): anchor + 30, the duplicate tie-break, no received date on the anchor, an explicit date wins, and a different service date does not trigger the rule.
  - `test_carc18_build_is_received_after_every_stored_claim_it_could_duplicate` (whole dataset): builds a CARC-18 claim for every (patient, procedure CPT) pair and asserts its received date is strictly after every stored claim with the same subscriber + CPT + service date.

### Deviations from CLAUDE.md / the review request
| What changed | Why | Evidence |
|---|---|---|
| The anchor rule applies only when the build's service date **equals** the anchor's, not whenever an anchor exists | The finding is about a build that reuses the stored claim's date. With an explicit, different service date the build cannot duplicate the anchor, and pushing its received date after the anchor's would distort days-to-file for a timely-filing build | unit test's last case |
| Tie-break by received date in `_anchor_claim` (not asked for) | Without it the anchor could be the earlier of two same-date claims, and the build could still land before the later one | unit test (C3/C9 case) |

### Test results
- **91 passed, 0 skipped, 0 failed** — `logs/stage-1-review-fixes-tests.txt` (run with `-rP`, so the dataset-wide test's printed counts are included)
- Dataset-wide test: **454 CARC-18 builds, 0 violations.** Under the old default, 241 of these 454 would have been received on or before a stored claim.
- Earlier run, kept as evidence: 90 passed, 1 failed — `logs/stage-1-review-fixes-tests-run1.txt`. The bug was in my new unit test. It expected "service + 14" for an anchor received on its service date, but anchor + 30 is always later in that case. I replaced that case with an anchor that has no received date.
- Count reconciliation with the review's "191 of 355": 355 is the number of distinct patients with a procedure claim. The test iterates over 454 distinct (patient, CPT) pairs (462 procedure claims, including stored duplicates), which covers every patient — `logs/stage-1-review-fixes-counts.txt`

### Not done / open questions
- None for this fix. The duplicate check itself is stage 2.

---

## Stage 2 — Checks and statistics

### Built
- `app/checks/types.py` — `ExtractedRules`, the interface Stage 1 will fill: `coverage_found`, `filing_limit_days`, `min_weeks`, `min_formal_pt_weeks`, `source`. It is keyword-only. Also one frozen facts dataclass per check, and `VerdictResult` (verdict, one-line reason, actions, caveats; `.line` gives `verdict — reason`)
- `app/checks/timely_filing.py`, `prior_auth.py`, `medical_necessity.py`, `duplicate.py`, `missing_information.py` — each has `gather` (pipeline step 2, facts) and `decide` (step 5, verdict), following the §8 table
- `app/checks/no_check.py` — the other five categories → `needs_human_review`, with a pointer to what to check (non-covered uses the §13 wording)
- `app/checks/runner.py` — `gather_facts(session, row)` runs only the check for the claim's own category; `decide(facts, rules)`
- `app/db/queries.py` — `find_prior_duplicate` (same subscriber + CPT + service date + rendering NPI, received strictly earlier)
- `app/db/extract.py` — `orm_to_row`, so stored, posted and built claims all reach the checks as the same dict
- `app/stats/recovery.py` — §9 fallback chain (payer+CARC+CPT → payer+CARC → CARC → none) with a minimum of 8 finished denials. The count is always returned with the rate, `small_sample` is set when n < 20, and percentages round half up
- `app/eval/checks_eval.py` — **evaluation only**. It reads ground truth and holds the hand-supplied thresholds (exactly the §5 "corpus states" table). A test checks that no pipeline module imports it or reads `ground_truth`
- `scripts/eval_checks.py` — prints full confusion matrices for all 878 denials and the spread of recovery estimates over the fallback levels

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| **Interpretation, confirmed by the user on 2026-12-05:** a null `min_formal_pt_weeks` means "no formal-PT requirement" and is not checked. Only a null `min_weeks` triggers review | §8 says "thresholds null → review". Read literally for both fields, every Cigna and lumbar-MRI case would be reviewed, because those policies state a duration but no separate formal-PT minimum. That contradicts §12's expected Cigna gap result (`probable_payer_error`) and the generator's ground truth. Risk: if Stage 1 fails to extract Aetna's PT rule, an Aetna claim would be judged on weeks alone. Stage 4 should make the extraction prompt distinguish "not required" from "not found" | `logs/stage-2-checks-eval.txt` (medical_necessity 80/80); `tests/test_checks.py::test_medical_necessity_verdicts` |
| Recovery estimate can exclude the claim being analysed (`exclude_claim_id`) | For a stored, finished claim, its own outcome is what is being estimated; counting it leaks the answer into the estimate | `test_claim_can_be_excluded_from_its_own_cohort` |
| Extra review branches not in §8: timely filing with a missing date; medical necessity for a CPT with no procedure family; duplicate with a match key missing, or frequency other than 1/7 (e.g. 8 void); missing information with a mix of a populated known RARC and an unknown RARC | Each is a case where the facts cannot support a verdict. A blank frequency is treated as original (1) | unit tests in `tests/test_checks.py` |
| Timely filing: exactly at the limit counts as on time (`days > limit` → valid) | Follows §8 literally ("days > limit") | `test_timely_filing_verdicts` (90 vs 90) |
| Added `scripts/eval_checks.py` and `app/eval/` | Readable confusion matrices for the reviewer; keeps ground-truth code out of the pipeline | `logs/stage-2-checks-eval.txt` |

### Test results
- **156 passed, 0 skipped, 0 failed** — `logs/stage-2-tests.txt` (with `-rP`, so the confusion counts printed by the tests are in the log)
- Earlier run, kept as evidence: 149 passed, 7 failed — `logs/stage-2-tests-run1.txt`. All 7 were my unit tests calling `ExtractedRules(True, 12, 6)` positionally, which put 12 into `filing_limit_days` instead of `min_weeks`. The ground-truth tests already passed in that run. Fix: `ExtractedRules` is now keyword-only, so that mistake raises a `TypeError` instead of silently using a wrong threshold. The calls were rewritten with keywords.
- **Acceptance: checks that need no LLM vs `ground_truth.expected_verdict` (100% required)**

  | Category | Agree | expected valid → valid | expected payer_error → payer_error | Off-diagonal |
  |---|---|---|---|---|
  | prior_auth | 150/150 | 134 | 16 | 0 |
  | duplicate | 155/155 | 104 | 51 | 0 |
  | missing_information | 161/161 | 141 | 20 | 0 |

- Timely filing and medical necessity, with hand-supplied thresholds (Cigna 90 days, Medicare 365, Aetna/UHC not stated; Aetna 12 weeks + 6 PT, Cigna 13 weeks, lumbar 6 weeks, UHC knee/hip not stated, UHC lumbar and Medicare no coverage document):
  - timely_filing: 219/219 (70 valid, 18 payer error, 131 review)
  - medical_necessity: 80/80 (24 valid, 4 payer error, 52 review)
  - Unit tests cover every branch, including the gap pattern (13 weeks / 3 weeks PT): an Aetna-style rule gives `valid_denial`, a Cigna-style rule gives `probable_payer_error`
- All 878 denials: 878/878 agree; the other categories (coding 60, eligibility 41, non-covered 12) are all `needs_human_review`, as expected — `logs/stage-2-checks-eval.txt`
- Statistics tests: the level used when it has 8; fallback to payer+carc and to carc; no estimate below 8 everywhere; pending and paid claims excluded; small-sample boundaries at 8, 19, 20, 50; self-exclusion; half-up rounding (1 of 8 → 13%); CARC normalisation
- Recovery estimates on the real data (878 denials, self excluded):
  - payer+carc+cpt: 300 (34.2%)
  - payer+carc: 530 (60.4%)
  - carc: 36 (4.1%)
  - none: 12 (1.4%)
  - small sample: 467 (53.2%). §9 expected about 60%; the difference may come from excluding the claim itself and from counting all 878 denials

### Not done / open questions
- ~~Confirm the null-PT interpretation above~~ — confirmed by the user on 2026-12-05: a null `min_formal_pt_weeks` means no PT requirement. Carry-over to stage 4: the extraction prompt must tell "the policy states no PT minimum" apart from "the PT rule was not found in the retrieved text", so a missed Aetna PT rule does not silently pass.
- Stage 4: extraction must give weeks, not months (Cigna "3 months" → 13 weeks here, the generator's value). If the LLM writes 12, patients with exactly 12 weeks flip from `valid_denial` to `probable_payer_error` under Cigna.
- Only 4 medical-necessity denials in the data are `probable_payer_error`, so that branch has little real-data coverage (the unit tests cover it).
- Verdict thresholds come from `app/eval` only in tests and evaluation; in the pipeline they will come from Stage-1 extraction (stage 4/5).

---

## Stage 3 — Ingestion and retrieval

### Built
- `app/retrieval/documents.py` — file name → metadata (§5 table: payer, doc_type, procedure or `"none"`); `Section` and `ParsedDocument` types
- `app/retrieval/sections.py` — turns heading/text events into sections; drop rules (references, bibliographies, tables of contents, policy history, transmittals, per-file boilerplate); `fold_small_sections` for PDF pseudo-headings
- `app/retrieval/parse_html.py` — BeautifulSoup parser. Removes script/style/nav/header/footer and reads `<main>` if present. Headings become markers; table cells are joined with `|`. Aetna bulletins keep only Policy, the code lists and Appendix. Cigna pages drop site boilerplate.
- `app/retrieval/parse_pdf.py` — PyMuPDF (`import pymupdf`):
  - drops repeated header/footer lines (margin + ≥3 pages), dot-leader TOC lines and rotated side text
  - detects headings from font size and boldness, with levels by size
  - keeps running chapter headers as level-0 headings
- `app/retrieval/chunker.py` — chunks within a section:
  - target 400 words, maximum 500 including overlap, 50-word overlap
  - paragraph splits, then sentence splits, then word splits
  - breadcrumb prefix on every chunk
  - chunks under 5 words dropped
  - `code_chunks()`: one chunk per CARC code, using the official description only (never the AI-written `note`)
- `app/retrieval/models.py` — `Embedder` and `Reranker` interfaces:
  - bge-small: normalised embeddings, with the BGE query instruction on queries
  - cross-encoder: raw logits
  - both load from the local Hugging Face cache first
- `app/retrieval/index.py` — Chroma persistent client with telemetry off, collections `policies` and `codes`, cosine space. We pass our own embeddings, so Chroma never downloads its default model.
- `app/retrieval/search.py` — `Retriever`. Each task applies its filter first (payer IN (claim payer, ALL), doc_type, procedure family for coverage), then:
  - dense top 20 plus BM25+ top 20 over the same filtered subset
  - RRF (k=60) → top 20, reranked against that task's own query
  - threshold: logit ≥ 0.0; quota: 3 per task
  - S# ids assigned across tasks, plus labelled sections and `format_context()`
  - task statuses: `ok`, `below_threshold` (message "No specific guidance found in <payer>'s documents"), `no_documents` (dropped), `no_procedure_family` (coverage search skipped)
  - `search_codes()` for the free-text path (§10.4)
- `scripts/download_models.py` — fetches both models with retries and prints files and sizes
- `scripts/build_index.py` — parses, chunks, embeds and stores. Prints per-file statistics, dropped sections and files with zero headings, then re-reads the stored index and checks it.
- `scripts/pick_examples.py` — the §12 example cases → `data/examples.json` (pulled forward; see deviations)
- `scripts/inspect_retrieval.py` — for each example: the claim facts, then per task the filter, queries and top 5 candidates. Each candidate shows file, page, chunk id, section, rerank/dense/BM25 ranks and its first 200 characters, plus whether it was kept. Ends with a summary, a payer cross-check and the score spread.
- `scripts/probe_medicare_filing.py` — evidence for open question 1 below (changes nothing)
- `tests/test_retrieval.py` (51 tests) — offline tests on a tiny corpus written at test time (PDFs drawn with PyMuPDF), with fake embedder and reranker
- `tests/retrieval_fixtures.py` — that tiny corpus and the fake models
- `tests/test_corpus_parsing.py` (8 tests) — parsing and chunking of the real corpus; offline, needs no models

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| Aetna bulletins also keep **Appendix** (§5 says Policy + code lists) | The Policy criteria point to it ("Kellgren-Lawrence Grade 3 or 4 (see Appendix)"). It is short (1–2 tables per bulletin). | `logs/stage-3-build-index.txt` l.224–229 (top-level sections indexed: Policy 27, code lists 34+8, Appendix 3) |
| More sections dropped than §5 lists: tables of contents, "Policy History", CMS "Transmittals", Cigna web boilerplate ("Interested in getting credentialed?", "Related Resources", …), Aetna hip "Glossary of Terms" (outside the Aetna allow-list) | None of them states a rule; TOCs and revision histories match every query weakly | `logs/stage-3-build-index.txt` l.24–38 |
| **BM25+** instead of plain BM25 (Okapi); only chunks containing a query term are ranked | In a small filtered subset, Okapi gives a term found in half the chunks an IDF of 0, so the exact CPT code scored nothing (seen in the tiny-corpus test) | `tests/test_retrieval.py::test_bm25_ranks_exact_cpt_code_first` |
| PDF headings: (a) a size counts as a heading size only if under 15% of the document's characters use it; (b) a "heading" introducing under 30 words is folded into its enclosing section as an inline label; (c) running chapter headers ("Chapter 10: Our claims process") become level-0 headings | (a) In the eviCore PDFs 9pt reference text outweighs the 12pt body. (b) Bold table labels in the UHC guide otherwise create hundreds of 5-word sections; folding happens only into the enclosing section, so nothing crosses a real section. (c) The UHC chapter titles appear in the body only in the TOC; without this, sections carried a stale chapter (first run: corrected claims under "Chapter 8: …pharmacy") | first run `logs/stage-3-retrieval-run1.txt` l.399–400; fixed `logs/stage-3-build-index.txt` l.19 and `tests/test_corpus_parsing.py::test_uhc_guide_sections_carry_their_real_chapter` |
| A small last piece of a section is folded into the chunk before it, so new text in a chunk can reach 450 words (target 400); body + overlap never exceeds 500 | Avoids 20-word tail chunks | `tests/test_corpus_parsing.py::test_chunk_sizes_within_limits` |
| `scripts/pick_examples.py` built now (CLAUDE.md lists it under §12 frontend) | Stage 3 acceptance needs "each example case". `data/*.json` is git-ignored, so the chosen cases are printed to a log. | `logs/stage-3-examples.txt` |
| Models load from the local cache first, and the download script retries | Connections to huggingface.co were reset repeatedly on this network | `logs/stage-3-model-download-run{1..4}-failed.txt`, `logs/stage-3-model-download.txt` l.66–99 |

### Test results
- **215 passed, 0 skipped, 0 failed** — `logs/stage-3-tests.txt`. That is 156 from earlier stages plus 59 new: 51 in `test_retrieval.py` and 8 in `test_corpus_parsing.py`. No test needs the network or the models.
- **Not saved:** while writing the new tests I ran them 4 times with failures, and those outputs were seen only in the terminal:
  - a section-label `KeyError` in the test
  - the quota test, and the BM25 Okapi zero-IDF problem → BM25+
  - a chunk-size bound that forgot tail folding
  - a wrong expectation in the running-title test

  Each was fixed in code or in the test before the saved run.
- **Model download:** `logs/stage-3-model-download.txt`.
  - bge-small-en-v1.5: 134.5 MB. Its files were fetched during runs 3–4 and the final run found them cached.
  - ms-marco-MiniLM-L-6-v2: 91.8 MB, after 7 failed attempts in the final run.
- **Index build:** `logs/stage-3-build-index.txt` (first build, before the chapter fix: `-run1`).
  - 15 files, 3,744 policy chunks and 407 CARC code chunks; embedding took 248 s on CPU.
  - Words per chunk min/median/max 5/82/440. Most sections in these documents are short and chunks never cross sections, so the median is well below the 200–400 target. 29 chunks are over 400 words.
  - Zero files without detected headings.
- **Acceptance checks:**
  - *No chunk ever crosses payers.*
    - Every stored chunk's payer matches its file (build log l.226).
    - Every one of the 260 reranked candidates across all example tasks has the claim's payer or ALL (`logs/stage-3-retrieval.txt`, "Payer check").
    - Tests: `test_filter_first_no_chunk_crosses_payers` (4 payers × 10 categories) and `test_chunk_payer_always_matches_its_file`.
  - *Aetna Background/References absent.*
    - 0 Aetna coverage chunks under Background or References; the indexed top-level sections are only Policy, the code lists and Appendix (build log l.227–228).
    - Tests: `test_aetna_background_and_references_are_not_indexed`, `test_known_background_text_absent`.
    - No chunk anywhere sits under a References or Bibliography heading (l.229).
  - *Live script:* `logs/stage-3-retrieval.txt`, covering 10 example cases.
    - Retrieval takes 1.3–3.1 s per claim on CPU after the models load.
    - Reranker scores: min −11.38, median −3.64, max +6.55; 61 of 260 candidates are at or above 0.0.
- **What the example cases retrieved:**
  - Aetna hip: the Policy "Medical Necessity" chunks, including the 12-week / half formal-PT rule (`aetna__coverage__hip#0002`, S3).
  - Cigna knee: the total-knee OA criteria with "at least three (3) months" of non-surgical management (`cigna__coverage__knee#0015`, S2).
  - UHC knee: the "refer to InterQual" coverage rationale.
  - Cigna filing: the "When to File" page (90 days) and its exceptions.
  - UHC missing information: the corrected-claim (frequency code 7) section of Chapter 10.

### Not done / open questions
1. **Needs your decision (routing, §6.6). Medicare late filing does not reach the claim filing limit.**
   - What happens:
     - For a Medicare CARC-29 claim, the routed `payer_manual: FILING` task finds nothing, because Medicare has no payer manual.
     - `cms_manual: FILING_GOOD_CAUSE` keeps three Chapter 29 passages about the deadline for filing *appeals*.
     - Chapter 1 §70 "Time Limitations for Filing Part A and Part B Claims" passes the threshold (+3.77) but ranks 11th and misses the quota.
   - Comparison: the existing FILING template run on `cms_manual` ranks §70 first and §70.7 (exceptions) second (`logs/stage-3-medicare-filing-probe.txt`).
   - Without §70, Stage 1 cannot extract the 12-month limit, so the Medicare late-filing example would go to review instead of `valid_denial`.
   - Options:
     - (a) add `cms_manual: FILING` to timely_filing in the routing table (it only matches Medicare);
     - (b) leave it and handle it in threshold/eval tuning.
2. **Aetna prior auth and duplicate return no guidance at threshold 0.0.**
   - Prior auth: the Aetna manual's general precertification passage (`aetna__manual#0108`, p.33) scores −6.44 against the long templated query.
   - Duplicate: the Aetna manual has no duplicate-claims guidance at all (only 3 incidental uses of "duplicate").
   - Both verdicts are deterministic (§8), so only the explanation is affected.
   - §7 says to tune the threshold later with the eval set; not tuned here.
3. **UHC guide supplements can outrank the main chapters.** For the UHC appeal task, the top kept chunk is from the *Oxford commercial supplement* (p.352). The section path names the supplement, so it is visible. A later fix could filter supplements by plan.
4. **For stage 4: Cigna knee S3 is the wrong procedure.** S3 (`cigna__coverage__knee#0011`) is the patellofemoral *partial* replacement criteria, which uses the same "three (3) months" wording. The extraction prompt must take the rule from the section matching the claim's procedure.
5. **Heading detection is heuristic.**
   - Some bold bullet lines become section names, e.g. "• Determine authorization/notification requirements…" in the UHC guide.
   - Some CMS paths carry a stale parent, e.g. "Leave of Absence 'Carve-Out' Example > 70 - Time Limitations…".
   - Page numbers and chunk text are unaffected.
6. **Not done here (later stages):** the context sent to the LLM (`format_context()` exists, but redaction and prompts are stage 4), and the retrieval eval set (§14 "Later").

---

## Stage 3 — review fixes

Review decision (stage 3, open question 1): option (a) as a **replacement**. In the timely_filing route, `cms_manual: FILING_GOOD_CAUSE` becomes `cms_manual: FILING`, and the FILING_GOOD_CAUSE template is removed. The 0.0 reranker threshold stays; it will be tuned with an eval set after stage 4.

### Built
- `app/core/routing.py` — timely_filing tasks are now `payer_manual: FILING · cms_manual: FILING`; `FILING_GOOD_CAUSE` removed from `QueryTemplate` and `QUERY_TEMPLATES`, with a comment giving the reason
- `app/retrieval/search.py` — removed the FILING_GOOD_CAUSE key terms and the "MEDICARE FILING RULES" label (the CMS task is labelled "FILING RULES" like the payer-manual one)
- `CLAUDE.md` §6.6 — routing table and template list updated, with a note on the change
- `tests/test_tables.py` — `test_routing_table_matches_claude_md` expects the new route
- `tests/test_retrieval.py` — `test_task_without_documents_returns_nothing_and_is_dropped` no longer refers to the removed label; new `test_medicare_timely_filing_searches_cms_manual_with_filing_query` (tiny corpus: the CMS task uses FILING and its first kept chunk has the "12 months" rule)
- `scripts/probe_medicare_filing.py` — **deleted**: it compared the two templates and cannot run once FILING_GOOD_CAUSE is gone. Its output, the evidence for this decision, stays in `logs/stage-3-medicare-filing-probe.txt`

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| None beyond the reviewed change above (CLAUDE.md §6.6 was updated to match) | | |

### Test results
- **216 passed, 0 skipped, 0 failed** — `logs/stage-3-review-fixes-tests.txt` (215 before, +1 new test; routing tests l.221–222, new Medicare test l.143)
- `scripts/inspect_retrieval.py` rerun — `logs/stage-3-review-fixes-retrieval.txt` (the stage 3 log `logs/stage-3-retrieval.txt` is kept unchanged as the before state). The index was not rebuilt; only the query side changed.
- **Medicare late-filing example (l.236–275) now keeps §70:**
  - S1 = `cms__manual__ch01-billing#0336`, "70 - Time Limitations for Filing Part A and Part B Claims", p.183, rerank +2.60 (l.257)
  - S2 = `cms__manual__ch01-billing#0356`, "70.7 - Exceptions Allowing Extension of Time Limit", p.190, +2.04 (l.260)
  - S3 = `cms__manual__ch29-appeals#0029`, "240.2 … Good Cause for Late Filing by Beneficiaries > A. Conditions", p.16, +1.99 (l.263)
- Cigna on-time late filing: unchanged (same FILING query on the Cigna payer manual; its CMS task has no documents and is dropped)
- Payer check over all 260 candidates: OK (l.465). Reranker scores: 54 of 260 at or above 0.0 (before: 61), because the Medicare task's chunks now score lower against the FILING query than the Chapter 29 chunks did against the good-cause query

### Not done / open questions
- S3 in the Medicare case is still a Chapter 29 appeals passage (good cause for *beneficiaries'* late appeals), which passes the threshold and fills the third slot. Stage 1 extraction must take the filing limit from §70 (S1), not from S3. Threshold or quota tuning with the eval set may remove it.
- Stage 3 open questions 2–6 (Aetna prior-auth/duplicate below threshold, UHC supplements, Cigna partial-knee chunk, heading heuristics) are unchanged.

## Stage 3 — fix heading detection

Review finding (after the stage 3 review fixes): PDF heading detection promoted non-headings to headings. In `logs/stage-3-review-fixes-retrieval.txt` §70 was nested under "Leave of Absence 'Carve-Out' Example" (the caption of an example at the end of §50), §70.7 under the bullet line "• Home health Requests for Anticipated Payment (RAPs) - Since by regulation", and kept chunks had bullet lines in their section paths. Requested rules: a bullet or numbered-list line is never a heading; a numbered manual heading ("70 -", "70.7 -") takes its level from its numbering and resets the path below the chapter; a line over ~15 words or a sentence fragment is not a heading.

### Built
- `app/retrieval/parse_pdf.py`
  - `BULLET_START`: a line starting with a bullet glyph (•, ·, ▪, Symbol-font private-use bullets …), "o ", "- ", "– ", or a list number "1." / "2)" is never a heading or a heading continuation. Lettered markers ("A. Multiple Offices") are still allowed, because CMS uses them for real sub-headings. Cause in CMS: the bullet glyph is set in 16pt, a rare large size, so the line's maximum span size made "• …" look like a large heading. Cause in Cigna and UHC: bold "o " and "• " list items.
  - `reads_like_heading(text)`: checked on the merged heading text (after wrapped lines are joined). A heading is rejected when it starts with a lowercase conjunction or preposition ("and access", "than HH PPS)."), ends like a sentence or mid-word ("reports.", "of ICD-"), or has unbalanced parentheses. A rejected heading stays as body text, so nothing is lost. Lowercase alone does not reject a heading: the Aetna manual writes its headings in lower case ("claims and more").
  - `section_number` / `numbered_depth` / `NUMBERED_HEADING`: "70 - …", "70.7 - …", "60.5- …", "60.4.3 – …". A space after the dash and a capital letter after it are required, so phone numbers ("1-800-…") and "3-month grace period" do not match.
  - `_NumberedLevels`:
    - Frame: the headings larger than the usual numbered-heading size that come before the first numbered heading (the manual title and "Chapter 1 - …").
    - A numbered heading nests only under open numbered sections whose number is a prefix of its own. Its level is base + (number of such ancestors) + 1, so §70 resets the path to frame > §70, and §70.7 sits under §70. If a parent heading was missed, its child attaches to the nearest real ancestor instead of to the wrong section.
    - A top-level number lower than the open one ("1 - Paper Claims" and "2 - Electronic Claims" inside §80) is a bold numbered list item. It is treated like an unnumbered heading.
    - An unnumbered heading inside a numbered section nests under it.
    - A heading in a frame size ends the numbered part.
    - Documents without numbered headings (every non-CMS PDF) keep plain font-size ranks.
  - `_is_heading_style`: the first line of a numbered heading may end with a comma (it wraps: "40.4 - Payment for Services Furnished After Termination, Expiration,"), and its section number does not count towards the 15-word limit ("240 - Time Limits for Filing Appeals & Good Cause for Extension of the Time Limit" has 14 words after the number). Without these two exceptions §240, §40.4 and §150.3 were not detected, and their sub-sections hung under the previous section.
- `app/retrieval/sections.py` — `fold_small_sections(..., keep=)`: headings for which `keep` returns True are never folded into their parent as an inline label. The PDF parser passes "is a numbered section", so a short numbered section such as "70.2 - Definition of a Claim" keeps its own citation.
- `scripts/heading_report.py` — reports, without embedding: words per chunk, chunks whose section path contains a bullet or list-item line, and the Medicare §70 and §70.7 chunk paths. It was run before and after the change.
- `tests/test_retrieval.py` — 29 new test cases:
  - `test_numbered_heading_depth` (9)
  - `test_reads_like_heading` (9)
  - `test_bullet_and_list_lines_are_never_headings` (7)
  - `test_numbered_manual_sections_nest_by_number_not_by_font`: a generated PDF reproducing the CMS layout — a 16pt caption in §50, then §70; a 16pt bullet line, then §70.7; a bold sentence tail
  - `test_numbered_levels_follow_real_ancestors`: missing parent, list item, unnumbered sub-heading, frame
  - `test_wrapped_numbered_heading_line_may_end_with_comma_and_exceed_15_words`
  - `test_fold_small_sections_never_folds_a_kept_heading`

### Before / after (`logs/stage-3-headings-before.txt`, `logs/stage-3-headings-after.txt`)
| | Before | After |
|---|---|---|
| Policy chunks | 3,744 | 3,317 |
| Words per chunk, min / median / max (all files) | 5 / 82 / 440 (l.2) | 5 / 102 / 443 (l.2) |
| Chunks under 30 words | 605 | 425 |
| Chunks whose section path contains a bullet/list-item line, whole index | 776 (l.23: UHC 718, CMS ch29 25, Cigna manual 18, CMS ch1 15) | 0 (l.23) |
| …among the 65 candidates shown in the retrieval log | 12 of 65; 8 of the 23 kept | 0 of 65; 0 of the 25 kept |

Medicare §70 / §70.7 chunk paths (after, l.26–33):
- `cms__manual__ch01-billing#0326` p.183: `Medicare Claims Processing Manual > Chapter 1 - General Billing Requirements > 70 - Time Limitations for Filing Part A and Part B Claims`
- `#0340` p.189, `#0341` p.190, `#0342` p.190: `Medicare Claims Processing Manual > Chapter 1 - General Billing Requirements > 70 - Time Limitations for Filing Part A and Part B Claims > 70.7 - Exceptions Allowing Extension of Time Limit`

(Before, l.40–47: §70 under `… > Leave of Absence "Carve-Out" Example`; §70.7 under `… > • Home health Requests for Anticipated Payment (RAPs) - Since by regulation`.)

Chunk ids changed because sections changed (e.g. §70 is now `#0326`, was `#0336`).

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| None. The heading rules refine §5 "detect headings from font size/boldness" | | |

### Test results
- **245 passed, 0 skipped, 0 failed** — `logs/stage-3-heading-fix-tests.txt` (216 before, +29 new cases, l.129–157; summary l.257)
- Two runs during development failed because of problems in the new test fixture, not in the parser. Those runs were not saved to logs.
  - The fixture's caption section had 28 words, so it was correctly folded as an inline label. The fixture text was made longer.
  - Base-14 Helvetica extracts "•" as "·" (U+00B7), so the test's text assertion was wrong. The parser already treats "·" as a bullet.
- Index rebuilt — `logs/stage-3-heading-fix-build-index.txt`: 3,317 policy chunks plus 407 code chunks (l.42). Every stored-index check is OK (l.214–220): payer matches file, no Aetna Background/References, no References sections.
- `scripts/inspect_retrieval.py` — `logs/stage-3-heading-fix-retrieval.txt`. Payer check over all 260 candidates: OK (l.465). 53 of 260 scores at or above 0.0 (l.466).

### Side effect on the Medicare late-filing example (needs a decision)
§70 is still S1, but **§70.7 is no longer kept**:
- S1 = `#0326` §70, +2.80 (l.257)
- S2 = `cms__manual__ch29-appeals#0029` (240.2, good cause for late *appeals* by beneficiaries), +2.78 (l.260)
- S3 = `ch29-appeals#0031` (240.3, the same for providers), +2.52 (l.263)
- §70.7 (`#0341`) scores +2.20 and is cut by the quota of 3 (l.266)

Before this fix it was S2 at +2.04, so its own score went up. The Chapter 29 chunks rose more (+1.99 → +2.78). Their breadcrumb now carries their correctly detected parent "240 - Time Limits for Filing Appeals & Good Cause for Extension of the Time Limit" (§240 was not detected before; see `_is_heading_style` above), and the reranker matches its words to the FILING query. Their content is still about appeal deadlines, which the stage 3 review ruled does not apply to a late claim. I did not change the threshold, the quota or the routing, because those are design decisions.

### Not done / open questions
- Medicare §70.7 has dropped out of the kept chunks (above). **Decision (user): leave it for the eval-set tuning after stage 4.** Threshold, quota and routing stay as they are. Until then, Stage 1 extraction for this case sees §70 (S1, the 12-month limit) but not the §70.7 exceptions.
- 425 chunks are still under 30 words, and the minimum is still 5 (the `MIN_CHUNK_WORDS` floor). A sample shows these are genuinely short sections: a one-sentence section, or a row of a contact table ("Grievance Administrator P.O. Box …"). They are not heading-detection errors. §7 says never to merge across sections, so they stay.
- UHC paths are still deep and sometimes odd (e.g. `Oxford commercial supplement > Radiology and cardiology procedures > Emergencies and urgent care > …`): the UHC guide has no numbered sections, so its levels still come from font sizes. Not addressed here.
- Stage 3 open questions 2–6 are unchanged.

---

## Stage 4 — LLM layer

Request: CLAUDE.md §10 and §14 stage 4, plus five carry-overs from earlier reviews:
1. units as stated, converted by code;
2. three formal-PT states;
3. verbatim quote checked against the cited chunk;
4. criteria only from the claim's own procedure section;
5. Cigna participating, so 90 days.

### Built
- `app/llm/client.py`
  - `OpenAICompatibleClient` for any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` from `.env`).
  - Retries with tenacity, only on `RateLimitError`, `APITimeoutError` and `APIConnectionError`: 6 attempts, exponential wait. The SDK's own retries are off.
  - Auth and bad-request errors fail at once. Their messages show only the error type and HTTP status, never the key.
  - `LLM.call(...)` redacts every message, checks nothing is left (`assert_clean`), and records prompt, response, tokens, latency and attempts (`CallRecord`).
- `app/llm/redact.py` — `Redactor`:
  - placeholders: subscriber ID → `{{MEMBER_ID}}`, patient name → `{{PATIENT_NAME}}`, rendering NPI → `{{PROVIDER_NPI}}`, billing NPI → `{{BILLING_NPI}}`;
  - `restore()` fills them back into the appeal letter;
  - name parts match whole words and are case-sensitive, so ordinary words that equal a surname survive.
- `app/llm/structured.py` — `ask_json`:
  - JSON mode, Pydantic validation plus optional extra checks;
  - on failure, one retry that quotes the error back to the model; then `None`, which the callers turn into review or a fallback.
- `app/llm/grounding.py` — the code-side guards:
  - `quote_in_chunk`: normalises whitespace, case, typographic quotes and dashes; at least 3 words.
  - `value_in_quote`: digits, number words, "half".
  - `chunk_index` (S# → chunk), citation parsing and stripping (`[S2]` and the full-width `【S2】`), and `unsupported_numbers`.
- `app/llm/prompts.py` — every prompt in one file.
- `app/llm/extraction.py` — Stage 1.
  - Schema: each value is `{value, unit, quote, source_id}`. Units: days / weeks / months / years, plus `fraction_of_conservative` for the PT share.
  - `formal_pt_status` is `stated` / `not_required` / `not_found`.
  - Code converts units: weeks ×1, months × 52/12, days ÷ 7 (to weeks); days ×1, weeks ×7, months × 365/12 (to days). Rounding is half-up (`round(182.5)` is 182 in Python).
  - Each value passes five checks, or becomes null. The reason is recorded in `ExtractionOutcome.values`.
    1. The source id exists.
    2. The quote is in that chunk.
    3. The quote contains the value.
    4. The chunk's section is not a sibling procedure (`other_procedure_in_section`).
    5. For filing: the quote is not the non-participating limit.
  - Necessity values must come from `coverage_policy` passages.
  - The PT states map as follows:
    - `stated`: PT minimum = the converted value. A fraction is multiplied by the verified conservative minimum and rounded up.
    - `not_required`: PT minimum = null with `pt_rule_known=True`, but only if the conservative duration was itself verified.
    - `not_found`, or a `stated` value that failed a check: `pt_rule_known=False`, so the check abstains.
- `app/llm/explanation.py` — Stage 2.
  - The verdict, facts, Stage-1 values, statistics label and labelled passages go in; JSON `explanation` and `recommended_actions` come out.
  - Code then:
    - strips `[S#]`/`[C#]` that are not in the context (C1 = the CARC, C2… = RARCs, from the code tables);
    - flags numbers that are not in the input;
    - puts the code's own actions first.
  - Fallback text if the reply is invalid twice.
- `app/llm/appeal.py` — appeal letter.
  - When:
    - probable_payer_error: always;
    - needs_human_review: only `on_request`, with a "VERIFY BEFORE SENDING" banner;
    - valid_denial: never (`AppealNotAllowed`).
  - Medicare letters are requests for redetermination.
  - Checks with one retry (added after the live runs, see below):
    - the letter cites at least one given passage, when there are passages;
    - no claim that anything is "enclosed" or "attached";
    - no passage id left in running text.
  - Passage ids in brackets or parentheses are removed by code. Placeholders are restored by code.
  - Extra instructions for the no-passages case and for review letters.
- `app/llm/free_text.py`
  - Search the codes collection for 5 candidates; the model picks one or "none", checked against the list.
  - The category comes from the CARC table; "none" or a failure → `other`.
- `app/checks/types.py`, `app/checks/medical_necessity.py`
  - New `ExtractedRules.pt_rule_known`.
  - New check step 5: a verified duration with an unknown PT rule → review ("its formal physical therapy requirement could not be confirmed").
- `app/core/procedures.py`
  - `SIBLING_SECTION_TERMS` and `other_procedure_in_section(cpt, section_path)`.
  - Examples: a total-knee claim rejects sections whose first two path levels say "partial knee" or "unicompartmental"; lumbar MRI rejects "cervical" and "thoracic".
- Tests:
  - `tests/llm_fixtures.py`: a scripted fake client, corpus-like passages and retrieval builders.
  - `tests/test_llm.py`: 61 offline tests.
  - `tests/test_llm_live.py`: 1 `@pytest.mark.live` test.
- `scripts/llm_smoke.py` — live smoke test.
  - Runs every example case through facts → retrieval → Stage 1 → verdict → statistics → Stage 2 → letter, plus 3 free-text reasons.
  - Logs each prompt exactly as sent (redacted) and each raw response.
  - Checks the API key is not in the log, and exits 1 if it is.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| `ExtractedRules.pt_rule_known` + a new review step in the medical-necessity check | Carry-over 2: "not_found" must go to review, not pass silently with a null PT minimum. CLAUDE.md §8 only had "thresholds null → review", and a null PT minimum means "no requirement". | `tests/test_llm.py` `test_pt_not_found_is_review_even_with_a_duration`, `test_pt_stated_but_unverified_is_review_not_a_silent_pass` (`logs/stage-4-tests.txt` l.130–132); live UHC case l.1164–1169 of `logs/stage-4-live.txt` |
| Unit `fraction_of_conservative` for the PT minimum | Aetna states the PT rule as "at least half of the necessary conservative therapy", not as weeks. The model reports 0.5; code computes ceil(0.5 × 12) = 6. | `test_aetna_half_of_conservative_therapy_becomes_6_weeks` (l.128); live Aetna l.150–166 |
| Conversions beyond the requested weeks/months/days | Filing limits are stated in months (Medicare "12 months" → 365 days) and could be in years; one table for both targets. Half-up rounding, because Python rounds 182.5 to 182. | `test_to_days[*]`, `test_to_weeks[*]` (l.116–127); live Medicare l.1483–1488 |
| Extra guards on top of "quote in chunk" | The quote must contain the value; the cited section must not name a sibling procedure (a code check, not only the prompt instruction of carry-over 4); a quote stating the non-participating limit is rejected (carry-over 5); necessity criteria only from `coverage_policy` passages. Each guard rejects values that the quote check alone would accept. | l.133–143 |
| `{{BILLING_NPI}}` placeholder in addition to the three in §10 | The 837 has a billing NPI as well as the rendering NPI; both are identifiers. | `test_redactor_replaces_and_restores_identifiers` (l.106), `test_full_pipeline_sends_no_identifier` (l.110) |
| Stage 1 is called only for timely_filing and medical_necessity, and not at all when no relevant passage passed the threshold | The other checks need no thresholds (§8 table). With nothing to read, the answer is already "not found", and a call would cost tokens for nothing. | `test_categories_without_thresholds_make_no_call`, `test_no_coverage_passages_means_no_call_and_review` (l.144–145) |
| Stage 2: numbers not in the input are **flagged**, not stripped | Removing a number from a sentence can change its meaning; §10.2 asks to validate citations, and the flag is visible in the output. Invalid citations **are** stripped. | `test_explanation_strips_invalid_citations_and_keeps_code_actions_first` (l.146); live: no flags in any example |
| Temperatures: 0 for Stage 1 and free text (as §10), 0.2 for the explanation, 0.3 for the letter | §10 fixes temperature only for Stage 1 and the free-text mapping. Slight variation makes the prose read less mechanically. | `app/llm/explanation.py`, `app/llm/appeal.py` |
| Appeal letter: passage markers removed; extra checks (enclosures, bare ids); extra instructions for no-passage and review letters | A payer cannot use "[S2]". The first live run produced invented content in three letters (below). | runs 1–3 below; tests l.150–155 |

### Live results (`logs/stage-4-live.txt`, model `openai/gpt-oss-120b` on Groq)
- **Verdict = expected verdict in 10 of 10 example cases** (summary at the end of the log).
- 24 LLM calls, 53,281 tokens (39,898 prompt, 13,383 completion).
  - 0 transport retries and 0 failed calls.
  - One validation retry: the Cigna letter's first draft said "Enclosed", l.884.
- "API key check: the key is not present in this log."
- Stage 1 results:

  | Case | Extracted (as stated) | Code made | Verdict |
  |---|---|---|---|
  | Aetna gap, CPB 0287 (l.150–168) | 12 weeks; PT 0.5 of conservative | 12 wk / 6 wk PT | valid_denial (0 wk PT) |
  | Cigna gap, CMM-311 (l.460–475) | 3 months from S2 (Total Knee section, not the partial-knee S3); PT not_required | 13 wk | probable_payer_error |
  | UHC (l.1155–1169) | null; PT not_found | — | needs_human_review |
  | Medicare late filing (l.1483–1488) | 12 months | 365 days | valid_denial (507 days) |
  | Cigna on-time filing (l.1636–1641) | 90 days, participating (S2) | 90 days | probable_payer_error (85 days) |

- Stage 2: status ok in all 10. No invalid citations removed and no unsupported numbers flagged.
- Letters: 5 generated (4 probable_payer_error, 1 review "on request" with the banner). The UHC letter had 3 passage markers removed by code (l.1387).
- Live pytest: `logs/stage-4-live-test.txt`, 1 passed. The real model maps an authorization reason to 197 or 15, and the category comes from the table.

#### Letter problems found in the live runs, and what changed
The earlier runs are kept as evidence. The tests in all runs were the same 10 cases.

| Run | Problem in a letter | Change |
|---|---|---|
| 1 `logs/stage-4-live-run1.txt` | Cigna: "Enclosed are the medical records … and the operative report" (l.776); the model cannot know what is sent | `ENCLOSURE_CLAIM` check → retry. Run 2 l.890 and the final run l.884 show it firing; the retry was clean both times |
| 1 | Duplicate case, no passages: "In accordance with Aetna's policy that a duplicate denial requires …" (l.1875), a rule from nowhere | No-passages instruction: do not refer to any payer policy |
| 1 | UHC review letter: the policy "explicitly does not include any requirement …" (l.1244); the criteria are simply not in the corpus (they defer to InterQual) | Review instruction: do not claim the criteria are met or absent; ask the payer which criteria it applied |
| 2 `logs/stage-4-live-run2.txt` | Passage ids in forms the code did not strip: "(see S2)" (l.916), full-width "【S1】" (l.1397) | Full-width brackets are now citations; letters may not contain bare ids (retry) |
| 3 `logs/stage-4-live-run3.txt` | UHC letter **failed**: the model repeated "(see S1)" on the retry (l.1446–1451) | Code removes ids in parentheses itself, and only sends back ids in running text. A cosmetic slip should not cost the letter. |

Final run: no letter claims an enclosure, mentions a passage id, or cites a policy when no passage was given. The UHC review letter still says the coverage rationale "does not enumerate a minimum duration of conservative care". That is accurate for the retrieved text. The letter asks UHC to identify the criteria it applied, and carries the verify banner.

### Test results
- **306 passed, 1 deselected (the live test), 0 failed.** Full output: `logs/stage-4-tests.txt`.
  - Before this stage: 245.
  - +61 in `tests/test_llm.py` (l.99–159).
  - Summary line: l.318.
- Coverage of the request:
  - **Unit conversion**: `test_to_weeks`, `test_to_days`, `test_cigna_three_months_becomes_13_weeks`, `test_medicare_twelve_months_becomes_365_days`, `test_aetna_half_of_conservative_therapy_becomes_6_weeks`, `test_the_gap_patient_fails_aetna_and_passes_cigna` (l.116–129).
  - **The three PT states**: `test_pt_not_found_is_review_even_with_a_duration`, `test_pt_not_required_without_a_verified_duration_is_not_trusted`, `test_pt_stated_but_unverified_is_review_not_a_silent_pass`, plus the gap test (l.129–132).
  - **Quote not found → null**: `test_quote_not_found_makes_the_value_null`, `test_quote_must_contain_the_value`, `test_quote_matching_ignores_whitespace_case_and_typographic_quotes` (l.133–137).
  - **Wrong-procedure section ignored**: `test_partial_knee_section_is_ignored_for_a_total_knee_claim`, `test_same_quote_from_the_matching_section_is_accepted`, `test_partial_knee_claim_uses_the_partial_section` (l.138–140).
  - **Cigna 90 days**: `test_cigna_participating_90_days`, `test_non_participating_limit_is_rejected` (l.142–143).
  - **§14 list**:
    - validation failure → retry → review (l.111–115);
    - uncited value → null (l.134–135);
    - invalid citation stripped (l.146, 148–149);
    - redaction removes all identifiers (l.106–110).
- Live: `logs/stage-4-live-test.txt` (1 passed). Smoke script: `logs/stage-4-live.txt`, with its console output in `logs/stage-4-live-console.txt`.

### Not done / open questions
1. **Free text "received after the filing deadline" maps to CARC 166, not 29** (l.2278, l.2355).
   - The codes-collection search did not return 29 among its 5 candidates (297, 166, 298, 280, 291), and the model picked the closest one offered.
   - This is a retrieval problem, not the LLM.
   - Options, for the eval-set step: rerank the candidates, raise k, or add a keyword (BM25) leg to the codes search as the policy search has.
   - The other two reasons mapped correctly: 39 (prior_auth) and 18 (duplicate).
2. **Cigna commercial claims retrieve the Cigna Medicare Advantage manual** for the APPEAL task. S4 of the Cigna gap case is "2025 Cigna Healthcare Medicare Advantage Participating Provider Manual > … Provider Claims Dispute Process" (l.401), next to the commercial appeals page (S5, S6).
   - In run 1 the letter cited the MA dispute process (run 1, l.396–399 and the letter).
   - The metadata has no line of business, so the payer filter cannot tell them apart.
   - Fixing it means adding a metadata field or excluding `cigna__manual.pdf` for commercial claims, which changes §5/§7. Needs your decision.
3. **Letters for prior-auth and duplicate cases cite no passage**, because no Aetna passage passes the 0.0 threshold (stage 3 open question 2). These letters argue from the claim facts and the code meaning only, which the no-passages instruction now enforces. Threshold tuning with the eval set may change this.
4. **Weak appeal passages for Aetna.** For the Aetna gap case, the APPEAL task's kept chunk is "Claim status transaction > Provider portal" (l.126). The explanation is not affected (valid_denial), but this is a threshold/eval-set matter.
5. Medicare §70.7 (exceptions) is still not kept (stage 3 decision: eval tuning). Stage 1 took the 12-month limit from §70 (S1) as intended.
6. "Calls that needed retries" in the smoke summary counts transport retries only. Validation retries appear as "(attempt 2)" calls in the log.

---

## Stage 4 — free-text fix

Review follow-up: the free text "received after the filing deadline" mapped to CARC 166, because 29 was not among the 5 candidates (`logs/stage-4-live.txt` l.2278, l.2355). The other review follow-ups (the PT `not_required` guard, `line_of_business` filtering) were cancelled; see "Known demo limitations" below.

### Built
- `app/retrieval/search.py` — `Retriever.search_codes` is now hybrid, like the policy search:
  - dense (top 20) and BM25 (top 20) are merged with the existing `rrf`; it returns the top k with their RRF scores;
  - the BM25+ index is built in memory over the codes collection's documents (`_codes_subset`, built once), with the existing `tokenize`;
  - no reranker; the Chroma index was not rebuilt.
- `tests/test_retrieval.py` — `test_codes_search_keyword_half_finds_what_the_dense_half_misses`. With an embedder that makes the dense half rank codes arbitrarily, 29 is not in the dense top 5 but is in the hybrid top 5 for "received after the filing deadline".
- `scripts/free_text_check.py` — runs only the three free-text reasons against the real model. It logs the dense-only and hybrid top 5, the rank of the expected code, the LLM call as sent, and the choice.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| §10.4 "search the codes collection" is now hybrid (dense + BM25, RRF), not dense only. CLAUDE.md not edited, as requested. | Review follow-up 2 | `logs/stage-4-free-text-fix.txt` |

### Test results
- **307 passed, 1 deselected (live), 0 failed.** Full output: `logs/stage-4-free-text-fix-tests.txt`. The new test is at l.241; the summary is at l.319.
- Three free-text cases, real model (`logs/stage-4-free-text-fix.txt`; the key is not present in the log):

  | Text | Expected | Rank, dense only → hybrid | Chosen before | Chosen now |
  |---|---|---|---|---|
  | received after the filing deadline (l.4–41) | 29 | not in top 20 → **19** | 166 | **280 (still wrong)**, patient_eligibility |
  | without the required prior authorization (l.44–81) | 197 | 7 → 4 | 39 | **197** |
  | duplicates a previously processed claim (l.84–121) | 18 | 1 → 3 | 18 | 18 |

### Not done / open questions
- **The filing case is not fixed.** The BM25 leg does not bring 29 into the top 5 (l.7).
  - The reason says "deadline". CARC 29 says "The time limit for filing has expired", so the two share only the word "filing".
  - Meanwhile "claim", "received" and "plan" match many codes, among them eight codes with the identical description "Claim received by the medical plan, but benefits not available under this plan". Those take all 5 slots (l.10–14).
  - Options, not tried here:
    - offer the model more candidates (29 is at hybrid rank 19);
    - drop very common words from the BM25 query. A probe showed 29 reaching the top 5 only when words in more than ~4% of code texts are dropped, which sits just below "received" (18 codes) and "plan" (19). That cutoff would be tuned to this one example.
  - A cross-encoder rerank of the fused pool was also probed and did not bring 29 in.
  - Left for the retrieval eval set.
- **Known demo limitations (deliberately skipped):**
  - *PT `not_required` guard.* A `not_required` answer has no quote for code to check. If the model wrongly says Aetna has no PT minimum, the claim can pass on the weeks alone. In the stage 4 live run the model reported Aetna's PT rule correctly as "stated" (`logs/stage-4-live.txt` l.150–166), but nothing in code enforces it.
  - *`line_of_business` filtering.* Commercial Cigna claims can still retrieve the Cigna Medicare Advantage manual for the APPEAL task (`logs/stage-4-live.txt` l.401), and the Aetna manual's Medicare chapter is not separated either. A letter or explanation may cite MA rules for a commercial claim.

---

## Stage 5 — pipeline and API

### Built
- `app/analysis/pipeline.py` — `analyze(session, row, services)` runs §8 steps 1–8 in order:
  1. category (CARC table);
  2. facts (`gather_facts`);
  3. retrieval;
  4. Stage 1 extraction;
  5. verdict (`decide`);
  6. recovery statistics (the analysed claim is excluded from its own cohort);
  7. Stage 2 explanation;
  8. appeal letter.
  - The letter is drafted for probable_payer_error, and for needs_human_review only with `letter_on_request`, never for valid_denial.
  - It returns an `Analysis` with per-step timings and the LLM usage of this claim only (one `LLM` wrapper per analysis).
  - `to_json()` gives the API/UI shape: claim, category, verdict (reason, actions, caveats), facts, rules (extracted values with accept/reject reasons), statistics ("k of n", level, small-sample flag), explanation, recommended actions, sources (C# code meanings and S# passages with full text, for clickable citations), retrieval gaps, appeal letter, usage.
  - Retrieval and LLM steps are synchronous and run in a worker thread (`asyncio.to_thread`).
  - `UnavailableClient`: without an LLM key every LLM step fails into its existing fallback (extraction → review, explanation → fallback text, no letter), so the deterministic part still works.
- `app/api/main.py` — FastAPI with every §12 endpoint: `GET /health`, `/patients`, `/claims/{id}`, `/claims?payer=&carc=&cpt=&denied=&limit=`, `POST /analysis/claim` (claim id or raw 835+837), `/analysis/build`, `/analysis/free-text`, `/analysis/appeal-letter`, `/batch/triage` (501 until stage 6), `GET /stats/recovery`, `/examples`.
  - Start-up loads the retriever (Chroma + two models) and the LLM client once.
  - `create_app(services=, session_factory=)` lets tests inject fakes and a temporary database.
  - Run with `uvicorn app.api.main:app --port 8000`.
- `tests/test_api.py` — 10 offline tests with a fake retriever (corpus-like passages), a prompt-aware fake LLM (a valid reply per prompt kind) and the seeded temporary database:
  - one main path per verdict: valid_denial (missing field), probable_payer_error (auth on claim, with a letter), needs_human_review (plan exclusion; a letter only on request, with the banner);
  - the two LLM-extraction paths: Cigna gap build → 13 weeks → payer error; Medicare late filing → 365 days → valid denial;
  - raw 835/837 input, free text, no identifier sent to the LLM, the other endpoints, bad inputs.
- `scripts/eval_pipeline.py` — the full pipeline with the real models and LLM on every example case and a random sample of 40 generated denials. Ground truth is read only here, to score.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| `POST /batch/triage` returns 501 | Batch triage (§11) is stage 6 | `test_bad_inputs` (`logs/stage-5-tests.txt` l.20) |
| `/examples` drops the evaluation fields of `data/examples.json` (`expected_verdict`, candidate lists, `based_on_paid_claim`) | They come from ground truth, which must stay out of anything the analysis or UI reads (§12) | `test_health_patients_claims_stats_examples` |
| `/analysis/free-text` maps the text to a CARC, then builds a claim (`patient_id`, default "new") with that code and analyses it. A "none" mapping returns no analysis, with a note. | §12 lists only the inputs (payer, CPT, free text); this is the simplest way to reach a full analysis | `test_free_text_maps_to_a_candidate_then_analyses` |
| `/analysis/appeal-letter` re-runs the whole analysis with `letter_on_request=True` (no cache of earlier analyses) | Simplest; the letter needs the analysis's facts, rules and passages | `test_needs_human_review_plan_exclusion_letter_only_on_request` |
| Without an LLM key the API still starts (`UnavailableClient`) | The deterministic verdicts need no LLM; the LLM steps already have fallbacks | `GET /health` reports `"llm": "unavailable"` |
| A Stage-1 quote may contain "..." (or "…"): it is accepted if every piece appears verbatim in the cited chunk, in order, each piece has at least `MIN_QUOTE_WORDS` (3) words, and the number sits inside one piece. The extraction prompt also asks for one contiguous quote without "...". (Your decision (a)+(b).) | The model sometimes shortened a correct quote with a middle "...", so a correct value was rejected and two claims were sent to review | `logs/stage-5-eval.txt` l.11–15, l.61–67; tests `logs/stage-5-quote-fix-tests.txt` l.148–151; examples rerun `logs/stage-5-quote-fix-examples.txt` l.11 |

### Test results
- **317 passed, 1 deselected (live), 0 failed.** Full output: `logs/stage-5-tests.txt`. The new API tests are at l.11–20; the summary is at l.329.

### End-to-end evaluation (`logs/stage-5-eval.txt`, model `openai/gpt-oss-120b`; the key is not present in the log)
- **Example cases: 9 of 10 verdicts match** (l.7–20, summary l.73–86).
- **Random sample of 40 of the 878 generated denials (seed 2026): 39 of 40 match** (l.25–70, summary l.89–103):

  | Category | n | Agree |
  |---|---|---|
  | duplicate | 11 | 11 |
  | prior_auth | 10 | 10 |
  | timely_filing | 10 | 10 |
  | missing_information | 4 | 4 |
  | medical_necessity | 3 | 2 |
  | coding_error | 1 | 1 |
  | patient_eligibility | 1 | 1 |

- Latency per claim (sample):
  - mean 7.1 s, median 6.2 s, p90 11.7 s, max 18.4 s;
  - mean by step: retrieval 1.6 s, extraction 0.4 s, explanation 4.4 s, letter 4.2 s (when drafted).
- Examples: mean 5.7 s.
- Models load in 14.9 s at start-up.
- Tokens:
  - sample: 91,866 for 40 claims (mean 2,297), 56 LLM calls;
  - examples: 43,185 for 10 claims (mean 4,318; medical-necessity cases are the largest, about 7–12k);
  - 0 failed calls, 0 explanation fallbacks; 10 letters drafted.
- The sample has only 3 medical-necessity claims: it is a random sample, as §14 asks, and that category is small in the data.

**Disagreements (2), the same cause; both abstain, neither gives a wrong verdict:**
1. `medicare_late_filing` example (l.11–15): expected valid_denial, got needs_human_review.
   - The model returned the right value (12 months, S1), but shortened its quote: "must be filed ... no later than 12 months, or 1 calendar year, after the date the services were furnished".
   - `quote_in_chunk` accepts only a contiguous quote (a trailing "..." is allowed, a middle one is not), so the value was rejected and no filing limit was known.
   - In the stage 4 live run the same case passed, because the model quoted without an ellipsis (`logs/stage-4-live.txt` l.1483–1488). Temperature 0 does not make the model's quoting fully repeatable.
2. `SYN-26-003841`, Aetna lumbar MRI, CARC 50 (l.61–67): expected valid_denial (2 weeks of care against 6), got needs_human_review.
   - Same cause: "Persistent back or neck pain with radiculopathy ... and no improvement after 6 weeks of conservative therapy".

### Quote fix (after the stage 5 run; your decision (a)+(b))
- `app/llm/grounding.py`:
  - `quote_in_chunk` splits a quote on "..." (NFKC turns "…" into "...");
  - every piece must appear verbatim in the chunk, in order, and have at least 3 words;
  - `value_in_quote` requires the number inside a single piece.
- `app/llm/prompts.py`: one extraction-prompt line asking for one contiguous quote, without "...".
- `tests/test_llm.py`, 4 new tests:
  - a gapped quote is accepted (with "..." and with "…");
  - pieces out of order → rejected;
  - a piece of 2 words → rejected;
  - a number split across pieces does not count.
- `scripts/eval_pipeline.py`: `--examples-only` (skips part B), for the rerun.
- **Tests: 321 passed, 1 deselected (live), 0 failed.** `logs/stage-5-quote-fix-tests.txt`; the new tests at l.148–151, the summary at l.333.
- **Live example rerun: 10 of 10 verdicts match** (`logs/stage-5-quote-fix-examples.txt` l.7–16, summary l.18–32; key check l.34).
  - `medicare_late_filing` is now valid_denial (l.11).
  - The prompt line alone may explain the fix in this run, so this run does not show which of (a) and (b) did it. Only the unit tests exercise (a) directly.
  - The random sample (part B) was not rerun. `SYN-26-003841`'s miss had the same cause, but it was not checked live.
- **One letter missing in this run.** `cigna_on_time_late_filing` (l.12): the verdict is right (probable_payer_error), but no letter.
  - The model's letter failed the letter checks twice (4 LLM calls).
  - The run does not record which check failed: `draft_appeal` returns None without its errors.
  - The same case was run twice more and produced a letter both times (`logs/stage-5-quote-fix-letter-diag.txt`). So this is variation at the letter's temperature 0.3, not the quote change.
  - The API shows the note "The model did not produce a valid letter after one retry."
- Examples latency: mean 12.2 s (was 5.7 s), max 34.5 s (`cigna_gap_necessity`).
  - The step means show the time is in the LLM steps: explanation 5.0 s, letter 6.9 s.
  - So the cause is probably slower Groq responses in this run.
  - Retrieval took 3.4 s against 1.6 s earlier. This was not investigated.

### Not done / open questions
1. ~~Quotes with "..." in the middle~~: decided (a)+(b); see "Quote fix" above and the deviations table.
2. Known demo limitations from stage 4 are unchanged: the PT `not_required` guard, `line_of_business` filtering, and the free-text filing case (29 not among the candidates).
3. The API has no authentication and no request limits (demo only). `/claims` returns patient names and IDs from the synthetic data.
4. Batch triage (`/batch/triage`) is stage 6.

## Stage 6 — batch triage
### Built
- `app/batch/triage.py` — features, encoding, elbow, KMeans, cluster labels, ranking. Code only, no LLM.
  - Features: payer, CARC, CPT (one-hot, `OneHotEncoder(handle_unknown="ignore")`) and log(1 + amount) (`StandardScaler`), in one `ColumnTransformer`.
  - Block weights are applied with `transformer_weights`: CARC 3.0, payer 2.0, CPT 1.5, amount 1.0 (§11).
  - The module docstring explains the old label-encoding bug that this stage removes.
  - Elbow: KMeans (`n_init=10`, `random_state=0`) for k = 2…min(10, n−1), capped at the number of distinct feature rows.
    - `choose_k` picks the k whose point lies furthest below the straight line from the first to the last point of the curve, both axes scaled to 0–1 (the "kneedle" idea, written out).
  - Label: the most common payer, CARC and CPT, each counted on its own, with purity (the share of claims matching each part, and all three).
  - Expected recovery per claim = amount × the §9 recovery rate; a claim with no estimate counts as 0 and is flagged.
  - Clusters are ranked by the sum; ties go to more claims, then to the label.
- `app/batch/service.py` — the batch end to end.
  - Loads the claims (claim ids, or a random sample of stored denials with a fixed seed). Paid claims are skipped and listed; unknown ids → 404.
  - Gets a §9 estimate per claim. As in the single-claim analysis, the claim is left out of its own cohort.
  - Runs the triage, then the summary. `outcome_json` is the API/UI shape: summary, elbow curve, ranked clusters with their claims, usage.
  - Each cluster has a `payer_breakdown` (per payer: claims, share, expected recovery; most claims first). Because clusters follow denial type and cost, this is where the payer detail is shown (decision below).
- `app/batch/summary.py` — the manager summary.
  - **One LLM call per batch** (§11), not one per claim.
  - Input: cluster labels and the numbers code computed. No claim ids or identifiers.
  - Numbers not in the input are flagged (`unsupported_numbers`).
  - If the LLM fails twice or is unreachable, code writes the summary from the same numbers (status "fallback").
- `app/llm/prompts.py` — `BATCH_SUMMARY_SYSTEM` / `BATCH_SUMMARY_USER`.
- `app/api/main.py` — `POST /batch/triage` takes `{"claim_ids": [...]}` or `{"sample": n, "seed": 2026}` (it returned 501 in stage 5).
- `scripts/triage_batch.py` — the live run: 100 sampled denials, real LLM for the summary → `logs/stage-6-triage.txt`.
- Tests:
  - `tests/test_batch.py`, 10 tests: one-hot encoding, weights and scaling, k range, elbow choice, clustering 3 separate groups, ranking with no-estimate claims, labels and purity, "mixed" labels, summary number flag, summary fallback.
  - `tests/test_api.py`, 2 new endpoint tests.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| A label part names a single value only when at least half the cluster shares it (`MIN_LABEL_PURITY = 0.5`). Otherwise it reads "mixed payers (most common: Aetna, 38%)". The summary prompt says to keep "mixed". | §11's "label by the most common value" made a cluster that is 38% Aetna and 38% CPT 27447 read "Aetna · CARC 197 · 27447". The LLM summary then called it the Aetna cluster. | run 1: `logs/stage-6-triage-run1.txt` l.22–24 and the summary at l.75; after the change: `logs/stage-6-triage.txt` l.22, summary l.75; test `logs/stage-6-tests.txt` l.30 |
| The elbow rule is fixed in code: largest gap below the first–last line | §11 says "elbow method" without a rule; a rule in code makes k repeatable and explainable | `test_choose_k_picks_the_elbow` (l.26); curve at `logs/stage-6-triage.txt` l.7–15 |
| k is also capped at the number of distinct feature rows | KMeans cannot make more clusters than distinct points | `test_k_range_is_2_to_min_10_and_n_minus_1` (l.25) |
| The sample batch is drawn from all stored denials, including finished ones | The demo needs a repeatable batch. In real use the batch would be open (pending) denials. | `app/batch/service.py` `sample_ids` |

### Test results
- **333 passed, 1 deselected (live), 0 failed.** Full output: `logs/stage-6-tests.txt`. The batch tests are at l.21–32; the summary is at l.345.

### Live run (`logs/stage-6-triage.txt`; 100 denials, seed 2026; LLM `openai/gpt-oss-120b`; the key is not present in any log)
- **Elbow** (l.7–15):

  | k | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 |
  |---|---|---|---|---|---|---|---|---|---|
  | inertia | 1095.5 | 893.0 | 714.4 | **581.9** | 494.1 | 460.5 | 432.2 | 400.6 | 377.2 |

  **Chosen k = 5.** The curve bends gently; there is no sharp elbow.
- **Batch:** 100 claims, $657,885 billed, expected recovery $181,075; every claim had an estimate (l.20).
- **Clusters, ranked** (l.22–71). Each cluster is in effect one denial code × one cost band; payers and procedures are mixed.

  | # | Claims | Billed | Expected recovery | What it is |
  |---|---|---|---|---|
  | 1 | 16 | $352,770 | $103,900 | CARC 197 (prior auth, 100%) on expensive procedures (knee/hip replacements and lumbar MRIs); payers mixed (Aetna 6, UHC 6, Cigna 4) |
  | 2 | 11 | $255,694 | $66,801 | CARC 50 (medical necessity, 100%), mostly Medicare (64%); procedures mixed (MRI, knee, hip) |
  | 3 | 28 | $41,409 | $6,938 | CARC 18 (duplicate, 71%), plus 6 × CARC 4 and one each of 97 and 27; low-cost visits and PT; payers mixed (UHC 43%) |
  | 4 | 21 | $3,974 | $2,636 | CARC 16 (missing information, 100%), low-cost visits and PT; payers mixed |
  | 5 | 24 | $4,038 | $799 | CARC 29 (timely filing, 100%), low-cost visits and PT; payers mixed |
- **Summary** (l.73–77): status ok.
  - It names the clusters as "mixed" and says once that expected recovery is an estimate.
  - Numbers not found in the input: none.
- **Speed:** 5.7 s for the whole batch (statistics for 100 claims, 10 KMeans fits, 1 LLM call). Tokens: 802 prompt and 1,014 completion (l.79).
  - Without the LLM, the same batch took 1.3 s in an earlier smoke run (console only, not logged).

### Not done / open questions
1. **Decided: keep §11 as it is (weights and k range unchanged).**
   - Clusters group by denial code and cost, not by payer (live run above).
     - With these weights, a payer difference is 2√2 ≈ 2.8 apart and a CARC difference 3√2 ≈ 4.2.
     - The amount alone (standard-scaled log; procedures around $30k, visits around $200) splits the claims into two cost bands.
     - With at most 10 clusters for about 10 CARCs × 4 payers, payers are mixed, and small CARCs (4, 97, 27) are absorbed into bigger clusters (cluster 3).
   - Your reason for keeping it: grouping by denial type and cost matches how a billing team works denials.
   - Payer detail is given per cluster as a payer breakdown in the triage API response (`payer_breakdown`; test `test_batch_triage_sample_ranked_with_one_llm_call`, `logs/stage-6-tests.txt` l.21).
2. Deadline urgency is not part of the ranking (§11, planned add-on). The API response says so (`out_of_scope`).
3. `/batch/triage` takes stored claim ids only. Uploading raw claims for a batch is left for the stage 7 page (it can send ids, or `sample`).
4. Earlier open items are unchanged: stage 4 demo limitations, and no API authentication.

## Stage 7 — frontend
### Built
- `frontend/streamlit_app.py` — entry point: `streamlit run frontend/streamlit_app.py`, with the API running (`uvicorn app.api.main:app --port 8000`). Three pages via `st.navigation`.
- `frontend/api_client.py` — the frontend's only route to the backend: `httpx` GET/POST to `API_BASE_URL` (from `.env`). API errors become a readable `ApiError`.
- `frontend/claim_page.py` — page 1, analyse one denial.
  - **Denial code mode:**
    - An examples dropdown fills the form from `GET /examples`.
    - Patient dropdown (existing patients labelled `MBR… · payer · history`, plus "New patient"); payer, locked to the patient's payer for existing patients.
    - Procedure code, grouped by family as in §6.4.
    - Denial code: the 10 codes in the data with plain labels, plus "Other code…", a searchable box over the full CARC list.
    - Extras per code, pre-filled: 29 → service date, received date, delay reason; 197 → auth number on claim; 16 → RARC and whether the field is empty; 18 → replacement claim; 50 → none.
    - A Randomize button.
  - **CARC 29 pre-fill:** service 2025-08-01, received 400 days later. That is past every filing limit the corpus states (Cigna 90 days, Medicare 12 months). The caption says Aetna and UHC state no limit, so those analyses abstain.
  - **Stored claims:** an example that is a stored claim is sent as `POST /analysis/claim` while its fields are unchanged; changing a field builds a new claim (`/analysis/build`).
  - **Free-text mode:** patient, payer, CPT and the payer's wording → `/analysis/free-text`. Shows the chosen code, the 5 candidates and the model's reason, then the analysis.
  - **Progress:** a status box lists the 8 pipeline steps while the request runs, then shows the measured time per step.
  - **Result:**
    - a coloured verdict badge (green probable payer error, red valid denial, amber needs review) with the code's reason line and the caveats;
    - a claim summary, with the build notes in an expander;
    - the explanation, with [S#]/[C#] highlighted; each cited source is a popover showing the passage text, section, page and rerank score;
    - the other retrieved passages, in an expander;
    - recommended actions;
    - recovery statistics as a percentage with "k of n", the level, and a small-sample badge;
    - the claim facts table;
    - the extracted rules, each with its value, accepted or rejected status, reason and quote;
    - the appeal letter in a text box with a download button. For needs_human_review the letter is not drafted automatically; a button requests it (`/analysis/appeal-letter`, "verify before sending").
- `frontend/batch_page.py` — page 2, batch triage.
  - Inputs: sample size (default 100) and seed (default 2026). Calls `POST /batch/triage`.
  - Shows totals, the manager summary (with its number check) and the ranked cluster table (label, claims, billed, expected recovery, payers, CARC purity).
  - Each cluster expands into its payer breakdown and top 10 claims. "Analyze" opens a chosen claim on page 1.
  - The elbow chart (Altair) marks the chosen k.
- `frontend/about_page.py` — page 3: what the system does, the deterministic-core table, the pipeline, and the known limitations (from this file, plus two found in this stage, below).
- `scripts/frontend_smoke.py` — replays against the running API the requests the pages sent during the manual check. Output: `logs/stage-7-api-responses.txt` (readable) and `.json` (full responses).
- `tests/test_frontend.py` — 4 offline tests with Streamlit's `AppTest` and a fake API client:
  - the CARC 29 build: 400-day pre-fill, red badge, citation marked, "2 of 17";
  - a stored example sent by id, then the letter button for a review case;
  - batch: summary, table with the payer breakdown, metrics;
  - About.
- `requirements.txt` — `altair` listed explicitly (it was already installed as a Streamlit dependency).

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| The spinner lists the 8 steps and then shows measured times per step; it does not show live progress per step | The API answers in one response; showing steps as "done" before they are would be invented progress | `frontend/claim_page.py` `run()` |
| The CARC 29 received date is pre-filled at service + 400 days, the same for every payer | Past both stated limits (90 days, 12 months) without the UI holding policy values; the analysis still reads the limit from the documents | browser check (below); `logs/stage-7-api-responses.txt` l.15–26 |
| Dropdown labels read the static lookup tables in `app/core` (procedures, CARC list, payer names) instead of an API endpoint | They are fixed code lists, not analysis. A `/codes` endpoint would only copy them. Every analysis still goes through the API. | `frontend/claim_page.py` imports |
| Entry file is `frontend/streamlit_app.py`, not `app.py` | Streamlit puts the script's folder on `sys.path`, so a file named `app.py` shadowed the backend package `app` (first launch: "No module named 'app.core'") | first launch, browser pane |
| Batch upload of a claims file is not built; the page uses the sample (size and seed) the stage 7 request specified | Not in the stage 7 page list; `/batch/triage` also accepts claim ids for later | — |

### Test results
- **337 passed, 1 deselected (live), 0 failed.** Full output: `logs/stage-7-tests.txt`. The frontend tests are at l.121–124; the summary is at the last line.

### Manual check (API and app run together; browser pane, 2026-12-07)
Every case was clicked through in the browser. `logs/stage-7-api-responses.txt` replays the same requests afterwards. The LLM text differs between runs; the verdicts, facts and statistics are code and match.

| Page / case | Request | Result |
|---|---|---|
| 1 · example "Cigna knee/hip" (build) | `/analysis/build` | **probable_payer_error** (green); rule "3 months → 13 weeks" with its quote; "3 of 11, small sample"; letter drafted, citing S2 and S4 (l.4–14). The S2 popover showed the passage text, page 15, rerank score 4.35. |
| 1 · new Medicare patient, CARC 29, pre-filled dates | `/analysis/build` | **valid_denial** (red): "filed 400 days after service; limit 365 days"; COB caveat shown; no letter (l.15–26) |
| 1 · example "UHC medical necessity" (stored claim) | `/analysis/claim` | **needs_human_review** (amber); no letter, button offered (l.27–37) |
| 1 · "Draft an appeal letter anyway" | `/analysis/appeal-letter` | Letter with the "VERIFY BEFORE SENDING" banner; name and member ID filled back in by code (l.38–48) |
| 1 · free text, prior-approval wording | `/analysis/free-text` | Mapped to **none**: candidates 297, 291, 298, 280, 292, no prior-auth code. The page shows the mapping and "needs human review" (l.49–54). See open questions. |
| 1 · free text, duplicate wording (stage 4 case) | `/analysis/free-text` | Mapped to **18** → probable_payer_error, letter drafted (l.55–66) |
| 2 · batch, 100, seed 2026 | `/batch/triage` | 5 clusters, $181,075 expected, the same as stage 6; elbow chart with k = 5 marked; payer breakdown and top claims per cluster (l.67–78) |
| 2 → 1 · "Analyze" on SYN-26-005606 from cluster #1 | `/analysis/claim` | Opened on page 1: valid_denial, no auth number (l.79–89) |
| 3 · About | — | Rendered |

Fixed during the check:
- the "↑" arrow on the recovery-rate metric (it suggested a trend);
- the cut-off small-sample badge and dollar metrics;
- a clipped elbow chart: the chart and table are now full width, stacked;
- inconsistent rounding: the purity shown as 12% here and 13% in the summary; now half-up everywhere;
- deprecated `use_container_width` (the server log warned).

The API key is not present in any file in `logs/`.

### Not done / open questions
1. **Free-text mapping can return "none" for a clear prior-auth wording** ("…without obtaining the required approval from the plan in advance").
   - The word "plan" pulls in five "Claim received by the medical plan…" codes, so 197 is not among the candidates (l.52).
   - This is the stage 4 codes-retrieval limitation (common words crowd out the right code), now seen on a second wording.
   - The model correctly answered "none" rather than forcing a code. Left for the retrieval eval set; listed on the About page.
2. **The explanation can describe a received number wrongly.**
   - In the browser, the explanation for SYN-26-005606 called the 44% recovery rate "44% … denied for the same reason". The statistics panel showed it correctly.
   - The number check only tests where a number came from, not what it is said to mean.
   - In the replay, the Medicare explanation computed "exceeds that by 35 days" itself, against the prompt; code flagged it (`unsupported numbers ['35']`, l.22).
   - Listed on the About page. A fix would be a prompt or check change in stage 4 code.
3. `.claude/launch.json` (the run configuration used for the check) is not committed: it is tooling for this environment, not part of the project.
4. Earlier open items are unchanged: stage 4 demo limitations, untuned retrieval thresholds, no API authentication.

## Stage 7 — review fixes
### Built
- `app/stats/recovery.py` — `RecoveryEstimate.sentence`: the statistics as one finished sentence written by code.
  - Example: "8 of 18 similar denials (44%) were later paid after appeal (same payer, denial code and procedure); small sample."
  - With no estimate: "No recovery estimate: fewer than 8 similar denials have a final outcome."
  - "Recovered" in the data means the appeal was overturned and the claim paid (the generator's `_assign_outcomes`), so "paid after appeal" is accurate.
- `app/llm/explanation.py`:
  - `explain(..., stats_sentence=...)` replaces `stats_label`; the pipeline and `scripts/llm_smoke.py` pass `stats.sentence`.
  - New `computed_differences(facts, rules)`. It runs only for the two checks that compare a fact with an extracted threshold, and only when both are known:
    - timely filing: "filed 35 days after the filing limit", or "filed N days before the filing limit ran out";
    - medical necessity: "N weeks short of / above the minimum conservative care" and the same for formal physical therapy; "exactly the minimum …" when equal.
  - These go into the prompt under "Differences computed by code".
- `app/llm/prompts.py` — two lines in `EXPLANATION_SYSTEM`:
  - differences may only be taken from the listed ones, never computed;
  - if the statistics are mentioned, the given sentence is copied word for word.
  - The user prompt labels the sentence and the differences section the same way.
- `frontend/claim_page.py` — free-text mode has a "Sample wordings" selectbox that fills the text box:
  - Prior authorization and Duplicate: the stage 4 test wordings.
  - Missing information: "This claim has a billing error and lacks the information needed for adjudication." Stage 4 had no missing-information wording (its third case was late filing). Two of six wordings I tried mapped to 16; this one has 16 as its top candidate, so it is the more robust choice. One that nearly copied CARC 16's official text was not used.
- `frontend/about_page.py` — the limitation about explanation numbers is updated to match.
- `scripts/frontend_smoke.py`:
  - adds the Aetna gap example (a "weeks short" difference) and the three sample wordings;
  - prints a total of unsupported numbers across all explanations.
- Tests:
  - `test_statistics_sentence_for_the_explanation`;
  - `test_differences_are_computed_by_code_only_when_the_check_ran` (late / on time / limit unknown, weeks short / above / equal, other categories, no rules);
  - `test_explanation_strips_invalid_citations_and_keeps_code_actions_first`, updated: the prompt carries the code's sentence and the difference;
  - `test_free_text_sample_wording_fills_the_box_and_is_sent`.

### Deviations from CLAUDE.md
| What changed | Why | Evidence |
|---|---|---|
| The explanation prompt gets the statistics as a finished sentence, plus differences computed by code | §9/§10.2: the LLM must not compute or reword numbers. Stage 7 found a 44% recovery rate described as a denial rate, and a self-computed "35 days". | stage 7 open questions 1–2; `logs/stage-7-api-responses.txt` l.22 |
| Days *before* the limit, and weeks *above* a minimum, are also given (not only "past" and "short") | The on-time and criteria-met cases need the same difference, or the model computes it | `test_differences_are_computed_by_code_only_when_the_check_ran` |

### Test results
- **340 passed, 1 deselected (live), 0 failed.** Full output: `logs/stage-7-review-fixes-tests.txt`; new and changed tests at l.123, 177, 178, 287; the summary is at l.352.

### Live replay (`logs/stage-7-review-fixes-smoke.txt`, API restarted with the new code)
- **Explanations: 9; with unsupported numbers: 0** (l.125). The key is not present (l.127) or in any other file in `logs/`.
- The statistics sentence appears word for word in every explanation that mentions statistics: Cigna gap, Medicare late filing, both prior-auth cases, duplicate.
  - SYN-26-005606 now reads "8 of 18 similar denials (44%) were later paid after appeal …" (l.114–124). Before the fix it said "44% … were denied for the same reason".
- Differences are taken from code:
  - Medicare: "35 days beyond the 12-month (365-day) filing limit" (l.15–26), now in the input;
  - Aetna gap: "4 weeks above the minimum … 6 weeks short" (l.49–59);
  - Cigna: "exactly the minimum" (l.4–14).
- **Sample wordings** (l.66–101):
  - prior authorization → **197** → valid_denial;
  - duplicate → **18** → probable_payer_error;
  - missing information → **16** (top candidate) → needs_human_review: "no remark code (RARC) says which information is missing". That is the check's correct answer: a free-text denial carries no RARC.
- The stage 7 prior-approval wording still maps to none (l.60–65); it is unchanged and listed on the About page.
- First pass: the Cigna explanation copied a raw label, "(weeks of conservative care above the minimum: 0)". The differences are now phrased as plain clauses; the run above is the second pass. The first-pass log was overwritten by the rerun.

### Not done / open questions
- Stage 7 open questions 1 (free-text prior-approval wording → none) and 3 (`.claude/launch.json` not committed) are unchanged. Open question 2 (numbers in explanations) is addressed by this entry.
- The appeal letter prompt does not get the code's statistics sentence or differences (not asked). It already has its own unsupported-number flag.

## Stage 8 — README
### Built
- `README.md` — replaces the stage 0 placeholder (389 lines). It is written for a 3-minute read first: summary, Mermaid diagrams for the single-claim pipeline and batch triage, "How it works", and results. It then covers design decisions, limitations, tech stack, Windows setup commands (`python -m scripts.<name>`), corpus sources, project structure and a data note. The screenshots are commented-out placeholders under `docs/screenshots/`. No code was changed.

### Deviations from CLAUDE.md / the stage 8 request
| What changed | Why | Evidence |
|---|---|---|
| The setup section names `LLM_API_KEY` (and `LLM_MODEL`), not a Groq-specific key variable | The code reads the key from `LLM_API_KEY`; any OpenAI-compatible endpoint works, with Groq as the default base URL | `.env.example` l.5, 7; `app/core/config.py` |
| Corpus sources are named by publisher and document title; only the two Cigna HTML pages carry a URL in the file | Download URLs for the other files were not recorded; titles come from the PDF metadata and HTML `<title>`, so no URL was invented | `corpus/cigna__manual__*.html` canonical links |
| The results table shows both 9/10 (before) and 10/10 (after the quote fix) for the examples, and says the 40-claim sample (39/40) was **not** rerun after the fix | The sample predates the gapped-quote fix; reporting it as post-fix would be unsupported | `logs/stage-5-eval.txt` l.61–67, 82, 99; `logs/stage-5-quote-fix-examples.txt` l.28 |

### Numbers used and where they come from
- Dataset 6,095 / 400 / 878 — `logs/stage-0-generator.txt` l.2–4.
- Checks 878/878 by category — `logs/stage-2-checks-eval.txt` l.1–51.
- Index 3,317 + 407 chunks, median 102 words — `logs/stage-3-heading-fix-build-index.txt` l.42, 45. Model sizes 134.5 + 91.8 MB — `logs/stage-3-model-download.txt` l.37, 99.
- No cross-payer candidate (260 checked) — `logs/stage-3-review-fixes-retrieval.txt` l.465.
- Examples 10/10; latency 12.2/7.9/16.8/34.5 s; 5,102 tokens per claim; 21 calls — `logs/stage-5-quote-fix-examples.txt` l.21–32.
- Sample 39/40; latency 7.1/6.2/11.7/18.4 s; 2,297 tokens per claim; 56 calls, 0 failed — `logs/stage-5-eval.txt` l.89–103.
- Batch: elbow k=5 (l.7–15), $657,885 / $181,075 (l.20), top cluster (l.22–23), CARC purity (l.24–64), 5.7 s and 1 call (l.79) — `logs/stage-6-triage.txt`.
- 0 unsupported numbers in 9 explanations — `logs/stage-7-review-fixes-smoke.txt` l.125.
- 340 passed, 1 deselected — `logs/stage-7-review-fixes-tests.txt`.

### Test results
- Not rerun: this stage changed no code. The latest run is 340 passed, 1 deselected (live), 0 failed (`logs/stage-7-review-fixes-tests.txt`).

### Not done / open questions
- Screenshots are placeholders. They need `docs/screenshots/claim-result.png`, `citation-popover.png` and `batch-triage.png`.
- Deployment (Hugging Face Spaces) is not started, as instructed.
- Optional: rerun the 40-claim sample with the quote fix so the README can report a post-fix number.
