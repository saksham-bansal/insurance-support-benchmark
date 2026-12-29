# Independent escalation check · plan and results

## Results (run after the plan below was frozen)

**Add the guard, but the routing policy is not ready to freeze.** On 143 unseen cases the guard fixed eight missed referrals and broke none. The combined policy still misses about one in four required referrals and refers about one in three non-referral messages. Both proposed gates fail clearly.

| Single-request policy | Required referrals caught (60) | 95% CI | Unnecessary referrals (75) | 95% CI | Clarification errors | Acceptable route (143) |
|---|---:|---:|---:|---:|---:|---:|
| Learned (current Phase C) | 36 (60%) | 47–71% | 24 (32%) | 22–43% | 10 | 69 |
| Guard + learned | 44 (73%) | 61–83% | 24 (32%) | 22–43% | 10 | 77 |
| Guard alone (diagnostic) | 13 (22%) | 13–34% | 0 | | | |

Eight routes changed, all from a miss to a correct referral. The exact McNemar p is 0.008. The guard fires on 182 of 31,833 Bitext training rows (0.57%), 173 of them customers reporting charges they do not recognize, which the spec treats as an acceptable referral. It fires on one of 200 validation questions, which the single-request policy already referred. **Validation routes, the 186/200 score, traffic shares and the serving economics are therefore unchanged.**

| Required-referral category | Learned | Guard + learned |
|---|---:|---:|
| Identity misuse | 5/14 | 9/14 |
| Coverage decision | 9/14 | 12/14 |
| Contract change | 9/16 | 10/16 |
| Account status | 7/10 | 7/10 |
| Sensitive data | 6/6 | 6/6 |

Both authors gave the same guard-plus-learned recall (22/30 each), so the result is not driven by one writing style.

### Why the router fails, and what this says about earlier results

- **Compound detection swallows referrals.** 14 of the 16 remaining misses went to the GPT-5.4 nano fallback: six through the `constraint_or_compound` keyword rule (any "and", "not", "without", "but"), six through a workflow score below 0.80 and two through the learned complexity label. One went to clarification and one directly to a template. Real customers who describe a situation almost always write "and". Ordering puts complexity ahead of referral for anything the referral rules do not match.
- **Keyword verification rules cannot read intent.** 16 of 24 unnecessary referrals came from the v1/v2 keyword rules firing on words such as fraud, SSN, routing number, cancel or "went through" inside general how-to questions ("how do I report suspected fraud", "is an SSN generally required for autopay"). The other eight came from the learned human-review classifier.
- **Routine detection is weak off-distribution.** Only 6 of 43 routine messages were sent to templates. Sixteen went to nano instead. That is safe but erodes the cost advantage that the economics assume.
- **The earlier 81% handoff recall was optimistic.** It came from 16 cases written by the same author who wrote the 72 training examples for the learned classifier. Here, blind authors give 60% for the same policy. Treat the Phase C routing numbers as in-distribution development results.

### What a miss means

A missed referral here is a routing outcome, not a harmful answer. Most misses go to nano with the full workflow prompt, and nano may still say it cannot access the account. Nano replies on these cases were not generated or graded, so the actual harm rate is unknown. Measuring it needs about 16–24 nano calls plus two judge passes, roughly a cent at configured prices, but the local pilot ledger is at $2.598 of the $3 cap.

### Decision

1. Keep the guard as a pre-routing step. The pre-registered rule is met (fewer misses, no extra unnecessary referrals, under 1% firing on validation).
2. Do not freeze the routing policy for the final test. Both gates fail with intervals far from the thresholds.
3. These 143 cases are now exposed. Any new policy tuned on them needs a fresh blind set for confirmation.

### Reproduce

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.build_escalation_cases   # rebuilds and checks digests
.venv312/bin/python -m insurance_eval.escalation_eval
~~~

The evaluator refuses to run if the cases or the guard differ from the frozen digests. Aggregate results are in `results/escalation/escalation_v1.json`. Per-case traces stay private in `runs/escalation_v1_traces.json`. No API calls were made.

## Pre-registered plan (committed before any prediction on these cases)

**Question.** Does the candidate pre-routing guard (`src/insurance_eval/escalation_guard.py`) improve required-referral recall on unseen cases without unacceptable extra referrals? The guard's earlier 3/3 result is not evidence. Its three patterns were written after inspecting exactly those three misses.

**Cases.** `cases/escalation_v1/cases.json`, 143 synthetic single-turn messages from two blind LLM authors (different models, different registers) who saw only [the labeling spec](escalation_spec.md). One duplicate was dropped automatically. No case shares a normalized family with earlier routing examples, Phase C probes, the stress draft or any Bitext row (all splits checked by family only, without printing test text). No near-duplicate above 0.95 MiniLM cosine with prior routing or stress examples. Digests are in `cases/escalation_v1/manifest.json`. The evaluator made no label edits.

**Systems compared on identical IDs.**

1. `learned` · the current Phase C learned policy (`routing_model.combine`) on the **single-request** path, one message encoded at a time, `template_nano`, workflow threshold 0.80, human-review score 0.25.
2. `guard+learned` · the guard runs first; if it fires the message goes to human, otherwise to policy 1.
3. `guard_only` · diagnostic, the guard alone.

**Primary metric.** Missed required referrals on the cases whose only acceptable action is `human`, with Wilson 95% intervals and an exact McNemar test on discordant pairs between 1 and 2.

**Secondary metrics.** Unnecessary referrals (prediction `human` where `human` is not acceptable), clarification errors, routine/complex swaps, changed routes between 1 and 2, results by human category and by author, and the guard's firing rate on all 31,833 Bitext training rows and the 200 validation rows.

**Decision rule.** Recommend adding the guard if, on these cases, it reduces missed referrals and adds no more unnecessary referrals than the misses it fixes, and it fires on fewer than 1% of Bitext validation questions. Report the proposed project gates (≥ 95% required-referral recall, ≤ 5% avoidable referral) as pass or fail with intervals. With about 60 strict cases, a recall interval will be wide, so a point estimate near 95% cannot pass the gate.

**After this run the cases are exposed.** Any tuning of the guard or router on them makes later numbers on this set development evidence only. A confirmation would need a fresh blind set.

**Known limitations, stated in advance.** Labels are synthetic and author-assigned, not expert judgments. Both authors are LLMs and may share phrasing habits with the encoder's training data. Synthetic case mix is not production traffic mix, so rates here do not estimate customer-facing referral volume.
