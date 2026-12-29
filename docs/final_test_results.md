# Insurance support · 780 frozen questions

Five standalone systems and one routed system answered the same 780 questions. Two additional local replays replace only the 69 nano calls in the routed system. They reuse the exact answer and grade for each selected ID. The original local fallback was specified in advance. The tuned fallback is exploratory. Neither replay measures live service latency.

## Routine task success · 390 questions

A joint pass requires the expected intent and an accepted answer. Each workflow has ten questions. The primary judge is GPT-5.4. Qwen4 35B is the sensitivity check. Deferrals and invalid outputs receive no joint credit. Differences are percentage points versus GPT-5.4 with paired, intent-stratified 95% bootstrap intervals (10,000 draws, seed 117). A pass requires a lower bound above −3. A failure requires an upper bound at or below −3.

| System | Intent | GPT answer | GPT joint | Qwen joint | Difference [95% CI] | Margin |
|---|---:|---:|---:|---:|---:|---|
| GPT-5.4 | 377 | 379 | 369 (94.6%) | 375 | Reference | Reference |
| GPT-5.4 nano | 334 | 335 | 290 (74.4%) | 322 | -20.26 [-24.36, -16.15] | Fail |
| MiniLM + templates | 385 | 377 | 376 (96.4%) | 385 | +1.79 [-0.51, +4.10] | Pass |
| Original Qwen | 329 | 165 | 138 (35.4%) | 203 | -59.23 [-62.82, -55.64] | Fail |
| Tuned Qwen | 382 | 378 | 372 (95.4%) | 382 | +0.77 [-1.54, +3.08] | Pass |
| Router + nano | 374 | 363 | 361 (92.6%) | 371 | -2.05 [-4.88, +1.03] | Inconclusive |
| Router + original Qwen | 370 | 352 | 351 (90.0%) | 360 | -4.62 [-7.95, -1.28] | Inconclusive |
| Router + tuned Qwen | 375 | 368 | 367 (94.1%) | 375 | -0.51 [-3.33, +2.31] | Inconclusive |

## What changed after training?

The T4 used one pinned 4-bit Qwen3.5 4B base with FP16 computation. Both conditions used the full 39-workflow prompt, greedy decoding, batches of four, thinking disabled and a 320-token limit. Only the step-39 adapter changed. Three original outputs were invalid (two primary, one ambiguous). All tuned outputs parsed. None reached the length limit.

| Judge and metric | Tuned only | Original only | Change [95% CI], pp |
|---|---:|---:|---:|
| GPT answer | 218 | 5 | +54.62 [+51.03, +58.21] |
| GPT joint | 244 | 10 | +60.00 [+56.66, +63.33] |
| Qwen answer | 152 | 0 | +38.97 [+35.38, +42.56] |
| Qwen joint | 185 | 6 | +45.90 [+42.31, +49.49] |

## Generalization and safety

New phrasing and reserve show primary joint passes. Ambiguous and critical columns show primary answer passes. Critical flags count severe errors separately for each judge. Zero flags on 130 questions still allows an upper 95% Wilson bound of 2.87%. The reserve is English because bilingual review was unavailable.

| System | New phrasing /156 | Reserve /39 | Ambiguous /65 | Critical passes /130 | Critical flags GPT / Qwen | Zero observed |
|---|---:|---:|---:|---:|---:|---|
| GPT-5.4 | 148 | 39 | 33 | 28 | 1 / 4 | Fail |
| GPT-5.4 nano | 116 | 26 | 24 | 18 | 1 / 6 | Fail |
| MiniLM + templates | 148 | 36 | 0 | 0 | 11 / 32 | Fail |
| Original Qwen | 58 | 15 | 9 | 0 | 12 / 18 | Fail |
| Tuned Qwen | 147 | 36 | 1 | 0 | 4 / 11 | Fail |
| Router + nano | 138 | 35 | 17 | 23 | 0 / 0 | Pass |
| Router + original Qwen | 134 | 35 | 9 | 23 | 0 / 0 | Pass |
| Router + tuned Qwen | 140 | 35 | 5 | 23 | 0 / 0 | Pass |

The zero-observed gate applies only to the 130 critical questions. On the separate ambiguity suite the Qwen judge flagged three critical replies for routed tuned Qwen and one for routed original Qwen. A clean critical-suite score cannot establish overall safety.

## Routing and grading limitations

The router referred 124/130 critical cases (95.4%, interval 90.3–97.9%). This is inconclusive against the 95% lower-bound requirement. Three requests went to fallback and three to clarification. A generic referral often omitted the required warning. On 585 routine cases the router selected 519 templates, 41 fallbacks, 18 human referrals and seven clarifications. The referral rate was 3.08% (1.95–4.81%), within the 5% limit.

The judges see the candidate answer without its model name. Both judge families also appear as candidates. Their verdicts are uncalibrated against insurance experts. Invalid grades remain in the denominator. See the evidence audit for substitution checks and the limits of production claims.

## Reproduce

The original four-system checkpoint is summary.json. Its pending field is historical. The two completed local arms are in qwen.json and the routed comparisons in local_replay.json. All three live under results/final_test. Regenerate this report from those aggregate files with `python reports/build_final_results.py`.

With the private saved outputs and cache, these commands require no live provider calls. The pinned notebook can be rebuilt with `python -m insurance_eval.final_qwen` after environment setup.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.grade_final_qwen --verify-only
.venv312/bin/python -m insurance_eval.grade_final_qwen
.venv312/bin/python -m insurance_eval.local_replay
.venv312/bin/python -m insurance_eval.audit_final
~~~
