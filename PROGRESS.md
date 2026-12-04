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
