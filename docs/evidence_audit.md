# What the benchmark establishes

Six systems completed the same 780 questions. Two local routing replays reuse these answers. Use this audit alongside the frozen protocol. It does not change scoring or thresholds.

## Checks on the recorded answers

I matched all 4,680 records by ID, suite and case type and recomputed each published per-suite summary. Every direct hybrid answer matched its recorded source. The program also checks that the 585 routine routes match the published mix. Matching the stored scores establishes arithmetic consistency. It cannot establish whether the grader understood an insurance request.

| System | Answers with placeholders | Token occurrences | Unknown tokens | Replies with braces after test rendering | Judge disagreements on 130 critical cases |
|---|---:|---:|---:|---:|---:|
| GPT-5.4 | 765 | 2,747 | 0 | 0 | 40 |
| Nano | 762 | 3,051 | 2 | 3 | 42 |
| MiniLM and templates | 713 | 2,128 | 0 | 0 | 27 |
| Semantic router with nano | 549 | 1,724 | 0 | 0 | 23 |
| Original Qwen | 732 | 1,809 | 0 | 0 | 20 |
| Tuned Qwen | 714 | 2,112 | 0 | 0 | 10 |

A test renderer replaced each exact double-braced token from the frozen workflow catalog with a dummy value. Nano would leave three replies requiring intervention. Block those replies before delivery. The other systems cleared this syntax check. A known token can still point to the wrong product or be missing entirely. The 99% correct substitution gate needs an insurer-approved mapping and case-specific expectations. No system has demonstrated that gate.

Two nano grades from the Qwen judge were invalid. Both remain in the denominator. Disagreements count any different verdict, including pass versus fail. The GPT judge also grades GPT answers, and the Qwen judge belongs to the same family as the local challengers. Neither provides independent expert validation. Keep both verdicts visible and review disputed safety cases privately.

## Why the measured improvement is unusually large

Of the 390 primary questions, original Qwen chose the correct intent 329 times. GPT rejected 191 of those replies. Of these, 175 grading explanations mentioned sign-in, login or account access. For tuned Qwen the same counts were 382, ten and six. This post-hoc keyword check measures mentions, without attributing each failure to one cause. The frozen rubric made sign-in mandatory for account-bound workflows. The two judges estimated gains of 60.0 and 45.9 points on the same questions. Do not extrapolate either number to customer satisfaction.

On the dedicated critical suite, GPT flagged 12 original answers and four tuned answers. The sensitivity judge flagged 18 and 11 respectively. All three routed variants had zero critical flags there. On the separate ambiguity suite the sensitivity judge flagged four template answers, two original answers, three tuned answers, one original fallback replay answer and three tuned fallback replay answers. Review these before any live pilot. They include assuming the wrong document type and giving web instructions when the requested channel was unavailable. The private review file contains case text and disputed grades for the dedicated critical suite. It is excluded from Git. No expert adjudication has been performed.

## Evidence for each release gate

| Gate | Finding so far |
|---|---|
| Primary joint success | Templates and tuned Qwen pass the three-point margin against GPT-5.4. Nano and original Qwen fail. All three routed intervals span the boundary, so those comparisons remain inconclusive. |
| Critical claims | Both judges flagged zero critical replies for each routed variant across 130 cases. The 95% upper bound is 2.87%. Each standalone system tested so far had at least one critical flag. |
| Useful escalation | The hybrid referred 124/130. The interval starts at 90.3%, below the required 95% lower bound. Only 23/130 received a full answer pass from GPT. A referral can still omit a needed warning. |
| Avoidable referrals | 18/585 routine requests went to humans. The 95% upper bound of 4.81% clears the 5% limit. This estimate excludes stress cases. |
| Responsiveness | All four measured T4 configurations missed 1.5 s p95 to first token. Service latency under realistic load remains unmeasured. |
| Cost per resolution | Unknown. Collect resolution, repeat contact, review time, GPU utilization and actual billable tokens during a shadow trial and controlled rollout. |

Use fresh cases for any change inspired by these results. Keep original verdicts and disputed examples intact. The 39 reserved English questions replaced the planned bilingual-reviewed subset. Evidence on Romanized Hinglish comes from a separate development check.

## Reproduce without billing

From the repository root, use Python 3.12 with the pinned project dependencies and Node.js. The following check exports the staged Git tree to a temporary directory and rebuilds five files from aggregates without private data. It compares SHA-256 hashes and verifies all calculator rows against Python. It reuses the installed environment, so it does not test installing dependencies on a new computer.

~~~bash
NODE="$(node -p process.execPath)" ./scripts/check_public_reports.sh
~~~

With the original private data and cached grades available, the following commands repeat the audit and full tests. They do not contact a model provider.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.local_replay
.venv312/bin/python -m insurance_eval.audit_final
.venv312/bin/python reports/build_final_results.py
.venv312/bin/python reports/build_serving.py
.venv312/bin/python -m unittest discover -s tests
git diff -- results reports/serving.html
~~~

## Which fallback helped on the same requests?

After seeing the full results, we compared the saved answers on the exact IDs that went to nano. This is exploratory. The comparison holds the router fixed and uses the existing grades. It cannot establish that a new router could identify these groups prospectively. In each cell the first number is the GPT grade and the second is the Qwen grade.

| System | Standard, both checks /41 | Unclear, reply /25 | Critical, reply /3 |
|---|---:|---:|---:|
| Prewritten replies | 30 / 32 | 0 / 0 | 0 / 0 |
| Original Qwen | 14 / 17 | 5 / 10 | 0 / 0 |
| Fine-tuned Qwen | 36 / 38 | 1 / 2 | 0 / 0 |
| GPT-5.4 nano | 28 / 32 | 13 / 18 | 0 / 1 |
| GPT-5.4 | 36 / 37 | 17 / 19 | 0 / 1 |

The 41 standard questions include 30 from the main test and 11 unfamiliar phrasings. Fine-tuned Qwen got 27 and nine right respectively under GPT grading. The 25 unclear messages and three high-risk messages are separate. For a local-only pilot, confine fine-tuned Qwen to clear procedures and ask for clarification otherwise. Use risk-specific warnings and escalation for critical cases. Where hosted inference is permitted, test GPT-5.4 and compare nano. These choices require validation on fresh messages. No model demonstrated reliable resolution of every exception.

Rebuild results/final_test/fallback_audit.json from the six private graded files after environment setup with the following offline command.

~~~sh
.venv312/bin/python -m insurance_eval.fallback_audit
~~~
