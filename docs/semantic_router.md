# Semantic escalation router · development redesign (v2)

## Why redesign

On the blind `escalation_v1` check ([docs/escalation_eval.md](escalation_eval.md)), `guard + learned` caught only 44/60 required referrals (73%, CI 61–83%) and referred 24/75 non-referral messages (32%, CI 22–43%). Two structural flaws caused most errors:

1. **Keyword ordering:** `router.py`'s `COMPLEX` rule (`and`, `not`, `without`, `but`) and low workflow confidence routed 14/16 missed referrals to the fallback generator before a semantic referral check could fire.
2. **Word-list verification rules + tiny training set:** `router.py` (`VERIFY`) and `router_v2.py` (`ACCOUNT`) fired on bare words (`fraud`, `ssn`, `cancel`, `went through`) inside general how-to questions (16/24 unnecessary referrals), while the learned classifier had only 72 single-author training examples plus 100 unfiltered Bitext rows.

## Architecture (`src/insurance_eval/semantic_router.py`)

Single-request (`batch=1`) inference on the existing frozen multilingual MiniLM ONNX encoder:

1. **High-precision deterministic guard (`hard_guard`):** runs `escalation_guard.guard` plus a strict `PII_ID` pattern matching only concrete identifiers (formatted SSNs, emails, 6+ digit numbers, prefixed policy/claim IDs) — never bare words like "ssn", "fraud", or "cancel". Fires on 0.57% of Bitext train (182/31,833, all from `escalation_guard`) and 1/200 validation (ID 8269, unrecognized charges).
2. **Stage A — Semantic safety gate (checked first):** binary L2 logistic regression `P(human | MiniLM embedding)` checked *before* clarification, complexity, or workflow confidence.
3. **Stage B — Non-human routing:** 3-class logistic regression (`routine` / `complex` / `clarify`) on non-human training examples, followed by the 0.80 workflow-confidence fallback for routine requests.

**Training data (`cases/routing_train_v2/train.json`):** 356 multi-author synthetic examples (formal narratives, casual chat/typos, Indian English/Hinglish/negations) plus the original 72 authored examples (`routing_cases`, `routing_check`) and 195 clean stratified Bitext `train` rows (5 per intent, excluding `hard_guard` hits). Strictly separated from `escalation_v1`, `stress_draft`, `routing_audit`, and all non-train Bitext splits by normalized `family()` and MiniLM cosine < 0.92.

**Hyperparameter selection (training CV only):** 5-fold stratified CV on training data selected `C = 10.0`, `human_threshold = 0.45` (CV recall 92.5%, FPR 8.0%, F2 0.9009). No parameters were tuned on `escalation_v1`.

## Exposed development comparison (`escalation_v1`, 143 cases)

Because `escalation_v1` was inspected during the prior milestone, treat these figures as **development diagnostics only**. Confirmation requires a fresh blind set (`escalation_v2`).

| Single-request policy | Required referrals (60) | 95% CI | Unnecessary referrals (75) | 95% CI | Clarify errors | Acceptable (143) |
|---|---:|---:|---:|---:|---:|---:|
| Learned (Phase C) | 36 (60.0%) | 47–71% | 24 (32.0%) | 22–43% | 10 | 69 |
| Guard + learned | 44 (73.3%) | 61–83% | 24 (32.0%) | 22–43% | 10 | 77 |
| Semantic only | 57 (95.0%) | 86–98% | 9 (12.0%) | 6–21% | 10 | 101 |
| **Hard guard + semantic** | **58 (96.7%)** | **89–99%** | **9 (12.0%)** | **6–21%** | **10** | **102** |

Paired vs. `guard + learned`:
- **Referrals:** 14 misses fixed, 0 lost (exact McNemar `p = 0.0001`). Both blind authors gave 29/30 recall. Per category: `account_status` 10/10, `contract_change` 16/16, `coverage_decision` 14/14, `sensitive_data` 6/6, `identity_misuse` 12/14 (both remaining misses went to nano via `low_score`, not templates).
- **Unnecessary referrals:** 19 fixed, 4 added (exact McNemar `p = 0.0026`). However, 12.0% (CI 6–21%) **still exceeds the proposed ≤ 5% avoidable-referral gate**, driven mainly by casual/Hinglish non-referral messages (`author_flash` 7/37 vs. `author_pro` 2/38).

## Impact on 200 Bitext validation questions (`batch=1`)

| Metric | `guard + learned` (`cpu.json`) | `hard_guard + semantic` |
|---|---:|---:|
| Templates / Nano / Human / Clarify | 169 / 18 / 8 / 5 | 184 / 8 / 7 / 1 |
| Qwen judge joint pass (`template_nano`) | 186 / 200 | 189 / 200 |
| Cached GPT-5.4 judge joint pass | 182 / 200 (batched) | 166 / 170 cached (22 uncached) |
| Nano API cost / 1,000 incoming | $0.0381 | $0.0169 |
| CPU latency p50 / p95 (arm64, 3 threads) | 3.68 / 4.92 ms | 3.60 / 4.68 ms |

## Reproduce

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.build_routing_train
.venv312/bin/python -m insurance_eval.semantic_router_eval
~~~

Aggregate output: `results/escalation/semantic_dev.json`. Private traces: `runs/semantic_dev_traces.json`, `runs/semantic_val_routes.json`. No API calls were made.
