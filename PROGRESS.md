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
