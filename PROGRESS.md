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
