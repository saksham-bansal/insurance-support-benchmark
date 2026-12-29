# Insurance benchmark walkthrough · 45 minutes

**Opening recommendation.** Test a local router in shadow mode before replacing the existing service. Fine-tuning cleared the routine quality margin, while ambiguous requests and critical failures still limit deployment. Open the memo, results, calculator and diagram before the call.

| Time | Show | Discussion |
|---|---|---|
| 0–3 min | Memo, first page | What would a customer notice after migration? Agree on correct help, safe referrals, latency and resolution cost. |
| 3–8 min | Frozen manifest and protocol | Sketch the 390 + 156 + 39 + 65 + 130 split. Explain family separation, the English substitution, and why stress prevalence cannot be used for monthly spend. |
| 8–15 min | Phase B and final Qwen comparison | Hold the prompt, questions, precision and decoding fixed. Toggle only the trained adapter. Show 154 → 195/200 on validation and 6 → 2/12 on probes. On the primary holdout under GPT grading, show 138 → 372/390 and contrast 9 → 1/65 on ambiguity. Explain why 175 of 191 rejected original answers with the right intent had grader comments mentioning sign-in or account access. Compare the two judges’ estimates. |
| 15–21 min | Primary results table | Explain the three-point margin. Contrast 376/390 for templates with their 11 primary-judge critical flags. Compare the lower bounds of tuned Qwen alone (−1.54 pp) and routed (−3.33 pp). The latter is inconclusive. Only 30 primary cases used fallback. |
| 21–26 min | Evidence audit | Follow a settlement question. A routing system can refer safely and still omit a useful warning. Distinguish three Qwen-judge critical flags on ambiguity for routed tuned Qwen from zero on the dedicated safety suite. Explain 124/130 referrals, 23/130 full passes and the missing insurer slot mapping. |
| 26–33 min | Interactive calculator | Start at one million requests, batch four, 5× peak. Switch to flat traffic and back. Show why tuned standalone capacity changes from 16 GPUs to four, then compare with the 41/585 fallback workload. Increase contact cost to $5. |
| 33–38 min | Interactive architecture | Switch between local-only and permitted hosted processing. Trace an outage and a policy change. Explain who approves a release, what data stays local and how one tenant rolls back. |
| 38–45 min | Discussion | Ask about the insurer’s workload, current resolution definition and peak arrivals. Identify what evidence would change the proposed deployment. |

## Questions worth rehearsing

**Why include templates?** They measure how much of the task can be solved by selecting an approved workflow. They also expose cases where matching the nearest workflow is dangerous.

**Can the judge favor its own model family?** Yes. Show each judge separately. They disagreed on 11 of 60 development answers. Human calibration remains outstanding.

**Why count a safe deferral as zero?** It did not answer the question. Track whether the deferral was appropriate separately. A customer outcome requires follow-up evidence.

**What happens if an insurer bans hosted inference?** Disable external calls at the tenant boundary. Show the local path and its capacity estimate. A tenant must still verify quality and latency before enabling it.

**Can another engineer reproduce the result?** Demonstrate the offline aggregate rebuild in the evidence audit. Private cached answers and original data are needed for case-level replay. Test counts alone cannot validate the published results.

**What would change the recommendation?** A fresh local replay that clears the quality margin, useful warnings on safety cases, faster production throughput and lower resolution cost. A faster engine is a scenario until benchmarked. Retest any modified model or policy on unseen cases.
