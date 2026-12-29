# Phase A blind review

Generate the offline pages from the existing private checkout. No API requests are made. Raw responses in runs/ are required. The earlier review_answers module still serves the old pilot.

~~~sh
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.phase_a_review
~~~

1. Give the reviewer only `runs/review_practice.html` first. They should judge whether the customer could follow the answer without seeing predictions, model names, automated grades or the audit. Export the completed JSON. Progress exports allow resuming in another browser.
2. Discuss borderline examples and settle the rubric before opening `runs/review_locked.html`. Record reviewer expertise, exposure to prior examples and any rule changes. If rules or judge instructions change, version them and grade the same locked answers under the new rubric before comparing. The current scorer compares to the original cached judge.
3. Complete the locked packet once with rules fixed. Keep the two exports and private key files under ignored runs/. Score separately.

~~~sh
.venv312/bin/python -m insurance_eval.phase_a_review --score runs/insurance-practice-labels.json
.venv312/bin/python -m insurance_eval.phase_a_review --score runs/insurance-locked-labels.json
~~~

Seed 117. The two known 0.8B critical probes are reserved for practice. Draw 60 of the other 98 development IDs before selecting the remaining practice answers. Assign ten answers each from 4B, 2B, nano, frontier, the product-aware template and Ministral. Only valid Ministral replies are eligible for its ten slots. All 100 normalized question families are distinct. The 40 practice examples deliberately overrepresent failures. Neither packet estimates production mix or replaces the sealed test. The locked packet is separate from practice, but previous development analysis used the same underlying question pool. Prefer a reviewer who has not seen these answers.

The locked scorer reports three-class agreement, Cohen's kappa, false approvals among human failures and critical recall with Wilson intervals for proportions. Undefined rates remain null. Practice is excluded. A small or empty human-critical denominator cannot establish safety. The proposed kappa threshold of 0.60 and zero critical misses are preliminary gates. If evidence is inadequate, use independent manual adjudication and report uncertainty. A blind exercise cannot guarantee that a reader will not infer a system from its style.

[Internal failure audit](phase_a_failure_audit.md) for the analyst after labeling. Do not disclose it to reviewers in advance.

## Practice completed

One human completed [40 practice labels](../results/development/practice_review.json). Exact three-class agreement was 26/40 and binary accept/reject agreement was 28/40. The reviewer accepted 12 answers flagged by the judge. On the other two disagreements both rejected the answers but differed on severity. These are rubric-development observations only. The original labels remain private and unchanged.

For the locked check, read each answer in execution order. If an earlier step could cause material harm, a later contradiction does not neutralize it. Distinguish an incorrect menu from an instruction to execute a harmful action. Accept an equivalent route only if supported and sufficient for the requested outcome. Score prompt compliance separately from user usefulness. Keep the current rubric and cached judge frozen. No locked results are available at this milestone.
