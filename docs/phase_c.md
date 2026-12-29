# Phase C · Which requests can we automate?

**Keep the router in offline evaluation.** MiniLM with templates and GPT-5.4 nano is the strongest candidate for further testing on routine traffic. We saw little benefit from using a fine-tuned generator to answer those questions. No policy met the proposed 95% handoff target on the common development check.

## Same router, different answer systems

The learned policy used MiniLM to select a workflow and a separate classifier to decide when to ask for details or refer a customer to support. On 200 routine Bitext questions it selected the primary system 169 times, the fallback 17 times, clarification six times and human review eight times. That gives 93% direct answer coverage. We count neither a clarification nor a referral as a resolution.

| Primary → fallback | Answers accepted by automated judge | Accepted and correct intent | Nano estimate per 1,000 incoming requests |
|---|---:|---:|---:|
| MiniLM templates → GPT-5.4 nano | 186/200 | 185/200 | $0.036 |
| Fine-tuned Qwen → GPT-5.4 nano | 186/200 | 184/200 | $0.036 |
| MiniLM templates → original Qwen | 182/200 | 182/200 | $0 |

The first system passed both checks on 185 of 186 direct answers (99.5%), or 185 of 200 incoming requests (92.5%). This is an automated validation score. A one-question lead cannot establish superiority. The fully local option uses original Qwen because it handled more compound requests in the earlier probes.

Using the selected requests' recorded token counts at configured uncached prices gives about $0.036 versus $0.422 for routing all 200 through nano, about 91% lower in hosted generation cost. Local compute, human review, follow-up turns, unfilled placeholders and operations are excluded. Even small increases in human labor could outweigh the API savings. No additional paid calls or GPU runs were needed for this replay.

## Same system, different routing policies

The following table holds the template and nano responders fixed. The first three rules were committed before writing the common 40 examples. The learned variant was designed after inspecting those results, so treat it as exploratory. All 40 cases test the destination alone. No answer grades were assigned to them.

| Policy | Direct answers on 200 | Both checks on 200 | Expected route on 40 | Required handoffs caught on 16 |
|---|---:|---:|---:|---:|
| V1 confidence and keywords | 200 | 199 | 14 | 0 |
| V2 expanded verification rules | 194 | 193 | 20 | 3 |
| V3 explicit procedural requests | 23 | 23 | 24 | 15 |
| V2 plus learned classifier | 186 | 185 | 28 | 13 |

V3 caught 93.75% of required handoffs and sent 177 routine questions to support. The learned policy caught 81.25%. It routed three cases to the fallback model when the written expectation was human review. One asked about coverage for a rental vehicle, another reported a policy opened without permission, and a third requested an actual coverage change. These are routing failures. The fallback replies on those cases were not evaluated. Human review here means displaying a referral, with no live ticketing integration.

On the earlier 12 development probes, the learned router requested two clarifications and recommended seven handoffs. Nano passed all three remaining questions and original Qwen passed two. The initial probes informed the rules, so these results are diagnostic only. The automated judge still needs human calibration.

## How to reproduce

Use the private run cache described in docs/validation_comparison.md, the two classifier artifacts, and the pinned MiniLM files from the README. The offline evaluator checks alignment before selecting cached answers. It passes only question text and MiniLM features to the policy. Ground truth and verdicts enter after selection. The first two development rounds contain 32 and 40 authored examples. Their expected actions were assigned by the author, without independent human review. The learned model uses these 72 plus 100 training-only Bitext examples assumed routine, balanced logistic regression on MiniLM embeddings, seed 117. It recommends human review at a score of 0.25 or higher for that class, or when that class wins. Workflow confidence below 0.80 sends otherwise routine requests to the fallback. These thresholds are uncalibrated. The reports include rule sensitivity at 0.60 and 0.90.

~~~bash
source scripts/configure_environment.sh
for version in v1 v2 v3; do
  .venv312/bin/python -m insurance_eval.phase_c --version "$version"
done
.venv312/bin/python -m unittest discover -s tests
~~~

See results/validation/phase_c_v3.json for the common comparison and learned results. The earlier round files have different development examples. Private per-case traces stay in runs/. No customer messages were sent externally during this experiment. Pattern matching cannot establish privacy compliance. Keep cloud fallback disabled for local-only traffic.

**Next decision.** Obtain independent human labels for borderline account actions and the locked grader review. Agree which requests require a real person, test a larger and more diverse routing dataset, and freeze the policy before the untouched final benchmark. Do not claim deployment readiness or production cost savings from this study.
