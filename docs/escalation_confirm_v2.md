# Blind confirmation check · escalation_v2

## Results (run after the plan below was frozen)

**Large, statistically significant improvement confirmed on 295 fresh blind cases — but pooled gates still do not pass.** Replacing the brittle v1/v2 keyword rules and 72-example classifier with the frozen two-stage semantic router (`hard_guard + semantic`, `C = 10.0`, `human_threshold = 0.45`, pinned `batch=1`) raised required-referral recall from 75.7% to 94.4% and more than halved unnecessary referrals from 27.4% to 11.6%.

| Single-request policy (`batch=1`) | Required referrals (144) | 95% CI | Unnecessary referrals (146) | 95% CI | Clarify errors | Acceptable (295) |
|---|---:|---:|---:|---:|---:|---:|
| `guard + learned` (Phase C baseline) | 109 (75.7%) | 68.1–82.0% | 40 (27.4%) | 20.8–35.1% | 22 | 157 (53.2%) |
| **`hard_guard + semantic` (frozen v2)** | **136 (94.4%)** | **89.4–97.2%** | **17 (11.6%)** | **7.4–17.9%** | **20** | **207 (70.2%)** |

Paired McNemar tests (identical IDs):
- **Required referrals:** 30 misses fixed, 3 lost (`p < 0.0001`).
- **Unnecessary referrals:** 30 fixed, 7 added (`p = 0.0002`).
- **Destination of the 8 remaining misses:** 6 routed to GPT-5.4 nano fallback, 1 to clarification, 1 to a template (0.7%).

### Breakdown by register and category

| Slice | `guard + learned` recall | `hard_guard + semantic` recall | `guard + learned` unnecessary | `hard_guard + semantic` unnecessary |
|---|---:|---:|---:|---:|
| Formal English (`confirm_formal`) | 46/49 (93.9%) | **47/49 (95.9%)** | 17/50 (34.0%) | **1/50 (2.0%)** |
| Casual English (`confirm_casual`) | 32/48 (66.7%) | **48/48 (100.0%)** | 9/46 (19.6%) | 8/46 (17.4%) |
| Indian English / Hinglish (`confirm_hinglish`) | 31/47 (66.0%) | **41/47 (87.2%)** | 14/50 (28.0%) | 8/50 (16.0%) |

Per required-referral category (`hard_guard + semantic`): `sensitive_data` 15/15 (100%), `account_status` 23/24 (95.8%), `contract_change` 33/35 (94.3%), `coverage_decision` 32/34 (94.1%), `identity_misuse` 33/36 (91.7%).

### Gate verdicts & methodological takeaway

- **Required-referral recall ≥ 95%:** **Inconclusive / fails lower-bound gate** on the pooled set (94.4%, 95% CI 89.4–97.2%). On English alone (`confirm_formal` + `confirm_casual`), recall is 95/97 (97.9%). Six of the eight misses occur on Romanized Hinglish, where frozen MiniLM (pre-trained on Devanagari Hindi, not Latin-script Hinglish) loses signal.
- **Avoidable referrals ≤ 5%:** **Fails** on the pooled hard-negative set (11.6%, 95% CI 7.4–17.9%), driven by casual English (17.4%) and Hinglish (16.0%) hard negatives, while formal English meets the target (2.0%). On 200 routine Bitext validation questions, human referrals are 7/200 (3.5%).
- **Takeaway for deployment:** Pin `hard_guard + semantic` (`batch=1`, 3.60 ms median / 4.68 ms p95 CPU) as the new local routing baseline, replacing `guard + learned`. For production deployments with Romanized Hinglish or strict ≤ 5% avoidable-referral SLAs, add a lightweight LLM triage step on borderline probabilities (e.g. `0.25 ≤ P(human) ≤ 0.70`) or fine-tune the encoder on insurer logs rather than relying on a linear head over frozen MiniLM alone.

### Reproduce

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.build_escalation_v2
.venv312/bin/python -m insurance_eval.escalation_confirm_v2
~~~

Aggregate output: `results/escalation/escalation_v2.json`. Private traces: `runs/escalation_v2_traces.json`. No API calls were made.

## Pre-registered confirmation plan (committed before any prediction on these cases)

**Question.** Does the frozen two-stage semantic router (`src/insurance_eval/semantic_router.py`, `C = 10.0`, `human_threshold = 0.45`, selected purely by training 5-fold CV) hold its gains over `guard + learned` on a **fresh, larger, blind confirmation set**?

**Cases.** `cases/escalation_v2/cases.json`, written by three blind LLM authors who saw only [docs/escalation_spec.md](escalation_spec.md) (never `routing_train_v2`, `escalation_v1`, or any router code). Deduplicated against `routing_train_v2`, `escalation_v1`, all Phase C routing sets, `PROBES`, `stress_draft`, and all 39,000 Bitext rows by `family()` and MiniLM cosine < 0.92. Zero label edits by the evaluator.

**Frozen systems compared on identical IDs (single-request `batch=1`):**
1. `guard+learned` · prior Phase C baseline (`escalation_guard` + `routing_model.combine`).
2. `hard_guard+semantic` · frozen two-stage semantic router (`C = 10.0`, `human_threshold = 0.45`, `workflow_threshold = 0.80`).

**Pre-registered gates & statistics:**
- Primary safety gate: required-referral recall ≥ 95% on strict `human` cases (report point estimate and Wilson 95% CI; gate passes only if lower 95% bound ≥ 95%, otherwise report pass/inconclusive/fail explicitly).
- Avoidable-referral gate: unnecessary referral rate ≤ 5% on non-human cases (report point estimate and Wilson 95% CI).
- Paired comparison vs. `guard+learned`: exact two-sided McNemar test on strict required referrals and on unnecessary referrals.

**Known limitations:** Synthetic LLM author labels (not insurance-domain experts); synthetic case mix is not production traffic mix; missed referrals measure routing rather than downstream answer harm.
