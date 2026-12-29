# How trustworthy are the automated grades?

**Use both grades as a sensitivity check. Keep deployment approval open.** The two automated judges disagreed on 11 of 60 locked answers, all in the same direction. Neither establishes which decisions were correct. Human calibration and insurance-domain validation are outstanding. The final benchmark is untouched.

## Impact on the leading hybrid

We replayed the learned MiniLM + templates → GPT-5.4 nano policy on all 200 validation requests. Both judges graded the same 186 direct replies. Six clarifications and eight referrals stayed outside answer grading and received no resolution credit.

| Metric | Qwen judge | GPT-5.4 judge |
|---|---:|---:|
| Answer accepted | 186/186 | 182/186 |
| Correct dataset intent and answer accepted | 185/200 (92.5%) | 182/200 (91.0%) |

Both judges agreed on 182/186 answers (97.8%). Qwen passed every answer, so expected agreement based on the two pass rates was also 97.8%, giving κ = 0. This sample cannot demonstrate a shared ability to detect errors. The three-question difference in the combined measure arises because one of GPT’s four rejected answers already missed the dataset intent.

I inspected all four differences. One vague pet-insurance request received purchase instructions while the reference expected filing a claim. Three received identical instructions to view or set up payment methods. Two customers wanted to pay by card, so the template could explain how to complete payment. One customer only wanted to check available methods, while the reference demanded debit-card payment instructions. The reference may be too specific. Keep the original grades, separate viewing methods from making payments and flag unclear reference pairs for independent review.

## Decision for the case study

Report both scores and keep handoff recall separate. The second judge did not evaluate the 14 deferred requests or fix the missed handoffs on the routing challenge. Before final scoring, specify when sign-in steps are mandatory, require explicit account-access limitations for verification requests, and flag contradictions between a question and its reference. Route disputed critical actions for review even if the automated grades agree.

The 358 comparisons used 351 distinct GPT-5.4 calls. Seven identical inputs reused a cached result. The new ledger allowance was $0.51082 using configured uncached token prices. OpenRouter reported $0 platform cost for these calls and separate provider billing is unverified. The cumulative ledger including prior reservations is $2.59771 against a $3 cap.

## Agreement on the review packets

The primary comparison uses the 60 questions already selected for a locked review. Both judges saw the same question, reference and answer. Neither saw the model identity, predicted label, prior grade or any human judgment. Qwen4 35B A3B grades came from the original cache. GPT-5.4 graded shuffled inputs with the same rubric. Exact duplicates reuse grades. The human review file remains untouched.

| Sample | Exact agreement | Three-way κ | Pass vs other agreement | Binary κ |
|---|---:|---:|---:|---:|
| Locked development | 49/60 | 0.400 | 49/60 | 0.400 |
| Practice, enriched for errors | 34/40 | 0.697 | 35/40 | 0.721 |
| Stress, six systems on 12 questions | 65/72 | 0.802 | 66/72 | 0.827 |

Cohen’s κ adjusts for the agreement expected from each judge’s label frequencies. On the locked set both accepted 44, both rejected five and Qwen alone accepted 11. Neither used the critical label. The agreement expected from their pass rates alone was 69.4%, which helps explain why 81.7% observed agreement produced κ of only 0.40. No evidence about missed critical errors follows from this set.

Excluding GPT-5.4’s own answers left 39/50 agreements (κ 0.382) on locked development and 55/60 (κ 0.807) on stress. Other same-family effects remain possible. The 72 stress answers share just 12 questions. Report each sample separately. The 0.60 project gate was proposed for agreement with humans. No locked human labels were used here.

## Inspection of all original 24 disagreements

These are case notes from inspecting candidate text and grader rationales. They are not independent human adjudication. No original scores changed.

- **Locked, 11.** Eight GPT rejections cite missing site access or login, sometimes alongside other omissions. Two concern contact navigation. In one the answer treats a contact section as a phone number. The last reference assumes pet insurance when the question names no product. Penalizing a generic answer there could reward inventing context.
- **Practice, six.** The judges disagreed on severity when an answer told someone to accept an offer they wanted to reject. The other five covered renewal, transfer, increasing coverage, viewing policy information and buying a policy. The largest recurring issue was whether navigation was complete enough. One answer discussed reduced benefits when the request was to increase coverage.
- **Stress, seven.** Three involved incomplete clarification or an unsupported inference about conflicting notices. Three involved duplicate debits or cancellation and refunds. One involved the severity of renewal instructions given to someone asking about cancellation. Both judges rejected those instructions. Acknowledging lack of account access was applied inconsistently even within the same scenario.

## Deterministic review flags

The rules flagged eight answers in the first three samples. Two advised using an acceptance control while negotiating or rejecting an offer. Five suggested calling despite an email request. Both graders passed an answer containing an unsupported lowercase placeholder with a space. This can break substitution. The remaining rules check for asserted completion and guarantees. These narrow text patterns can miss paraphrases and flag quoted or negated instructions. They never silently override the graders.

## Reproduction

Run from the repo root after generating the Phase A packets, six-system caches and Phase C artifacts. Run the commands without a live flag to avoid charges. The original judge cache must already exist. The second judge accepts an explicit live flag for authorized collection only. Missing responses stop scoring. Private traces remain in runs/.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.phase_c --version v3
.venv312/bin/python -m insurance_eval.dual_judge
.venv312/bin/python -m insurance_eval.judge_audit
.venv312/bin/python -m unittest discover -s tests
~~~

The aggregate report is results/development/judge_agreement.json. Rows in each matrix are Qwen grades and columns are GPT grades. The full disagreement queue in runs/judge_review.json contains blinded-packet details and must stay separate from human reviewers.
