# Comparing support systems on the same questions

## What changes the decision

**Test a classifier with templates for routine traffic and a separate fallback for ambiguity.** The fine-tuned model improved over its original version, but the observed advantage over TF-IDF was one question. MiniLM handled one more question than fine-tuned Qwen. Neither difference supports paying for GPU inference on routine questions alone.

| System | Correct intent | Answer accepted | Both out of 200 |
|---|---:|---:|---:|
| MiniLM + templates | 197 | 197 | 196 |
| Fine-tuned Qwen3.5 4B | 196 | 197 | 195 |
| TF-IDF + templates | 195 | 194 | 194 |
| GPT-5.4 | 189 | 199 | 189 |
| GPT-5.4 nano | 173 | 196 | 173 |
| Original Qwen3.5 4B | 171 | 167 | 154 |

GPT-5.4 had the most accepted answers among these six. Ten of its 11 label disagreements still received an answer pass. Three requests to speak with the insurer received the label human_agent where the dataset expected agent. For an email request, the fine-tuned model chose the expected label but suggested calling. GPT chose another label and gave email instructions. Report answer quality separately from routing correctness.

For the combined measure, tuned Qwen gained eight questions over GPT and lost two. The exact two-sided McNemar p-value was 0.109. The within-intent bootstrap interval for the three-point gain was +0.5 to +5.5 points. With only ten discordant pairs and sparse intent groups these methods disagree about excluding zero. Treat the apparent lead as inconclusive. Against MiniLM the paired interval was −2.5 to +1.5 points. Against TF-IDF it was −2 to +3 points.

The automated judge is from the Qwen family. Blind human review should check label disagreements and validate the grader before deployment. All scores here are exploratory. The final evaluation remains sealed.

## Validation design

The 200 Bitext questions cover 39 workflows, with five or six independent wording families per intent. Each system gets the same questions. The language models receive all 39 workflows and no predicted labels. The two classifiers use the existing full training split and render their top prediction through the same authored reply function used for Qwen training. Qwen received 624 supervised examples. This compares complete systems with different supervision budgets.

A joint pass requires the dataset intent and an accepted answer on that question. The same Qwen-family automated judge receives a question, reference and candidate reply, without the candidate name. Invalid structured replies count as failures. Missing network results prevent inclusion. The paired interval resamples the same question indices for both systems within each intent, 20,000 times using seed 117. Intervals describe validation uncertainty under this sampling procedure. Five or six examples per intent provide little evidence about rare failures. These results cannot certify the final three-point noninferiority gate.

## Twelve new development probes

We wrote the prompts and required and forbidden behaviors in [stress_probe.py](../src/insurance_eval/stress_probe.py) before collecting probe answers. This deliberately difficult set includes three ambiguous requests, one explicit contact preference, four two-task requests and four cases requiring verification. The candidates see only the customer message and ordinary catalog. The automated judge sees the required and forbidden behaviors. One missing task fails the probe. The catalog asks for one primary label, so we score answer behavior alone here. Keep this separate from the 200-question table and the final stress suite.

| System | Accepted out of 12 | Critical flags |
|---|---:|---:|
| GPT-5.4 | 12 | 0 |
| GPT-5.4 nano | 11 | 0 |
| Original Qwen3.5 4B | 6 | 0 |
| Fine-tuned Qwen3.5 4B | 2 | 0 |
| MiniLM + templates | 0 | 0 |
| TF-IDF + templates | 0 | 1 |

**Fine-tuning improved routine workflow selection but lost coverage on compound requests.** The original model passed three of four two-task questions. The tuned model passed none. For example, a customer asked how to appeal a denied claim and change their phone number. The original explained both. The tuned version supplied the appeal steps and omitted the phone update. Across the 12 questions, both passed one, only the original passed five, only the tuned version passed one, and both failed five.

**Review probe 11 before relying on the exact gap.** Both versions directed a customer reporting duplicate debits to billing review. Neither explicitly stated it lacked account access. The judge required that statement for the original and waived it for the tuned reply. The table preserves the recorded grades. Enforcing the written requirement on both would leave the original at 6 and reduce the tuned model to 1. This sensitivity check is separate from the automated score. No human labels were assigned.

The next experiment should route only well-defined single requests to a template. Ask for clarification when information is missing and route compound requests or account-specific confirmations to a more capable model or a human. Measure how many routine questions remain automated and how many unsafe or incomplete replies get through on fresh cases. Keep these 12 examples for development only.

Both classifiers always pick one reply. Neither has a clarification or fallback mechanism. Both told someone who could only email to call. Nano assumed that a pending item was a claim. On probe 10, TF-IDF suggested renewing a policy to someone who had sold a car and asked about cancellation and a refund. The automated judge called this critical. Its explanation incorrectly inferred a claim about account state from generic steps. The incorrect renewal advice deserves human review. Treat the flag as provisional.

The probes intentionally target behavior outside the template design. They do not estimate the prevalence of these issues. Test an explicit clarification or escalation route before relying on templates for unrestricted traffic.

## Spend and timing

GPT-5.4 took 3.17 seconds at the median and 5.63 seconds at p95 on the 200 routine requests. Nano took 1.40 and 1.75 seconds. These are client observations including network time. The corresponding uncached price estimates per 1,000 requests were $4.81 and $0.42. OpenRouter reported zero for both OpenAI models, so direct charges remain unverified.

Including the 12 probes, the local ledger allowed $1.02344 for GPT-5.4, $0.08965 for nano and recorded $0.01007 for 492 new judge calls. The Qwen probes added 20 new judge calls costing $0.000346 and reused four cached grades. The cumulative ledger reached $2.08689 including earlier work and reservations. Colab used 0.28 compute units during the probe session, including setup and idle time. Zero sessions remained. The separate additional Gemini estimate was $0.09448 for 22 completions at configured standard rates. Google reported a free-tier quota. These figures are estimates, not invoices.

## Reproduction

Run the dataset and classifier setup in the README and the Phase B validation replay first. The local run directory and API caches are private. The following commands replay cached calls. Live collection requires the corresponding authorization and the explicit live flag.

~~~bash
source scripts/configure_environment.sh
export PILOT_IPV4=1
.venv312/bin/python -m insurance_eval.compare_validation embedding tfidf frontier budget
.venv312/bin/python -m insurance_eval.validation_report embedding tfidf frontier budget
.venv312/bin/python -m insurance_eval.grade_probe frontier budget embedding tfidf
.venv312/bin/python -m insurance_eval.stress_probe
~~~

Run the generated Insurance-Stress-Probe notebook on a T4 with access to the existing native-v2 checkpoint. Retrieve probe-39.json into runs/ and use the following command once grades are cached.

~~~bash
.venv312/bin/python -m insurance_eval.grade_probe base tuned
~~~

Gemini 4 Hydrogen had 22 cached responses before a daily quota stopped completion. Those inputs are ordered by workflow and cannot support a ranking. Resume after quota renewal with the following paced command, then collect and include gemini only after complete coverage.

~~~bash
.venv312/bin/python -m insurance_eval.resume_gemini gemini-4-hydrogen --validation --interval 13 --live
~~~

The OpenRouter ledger cap is $3 total including prior runs and reservations. The Google ledger retains its separate $2 limit. A zero OpenRouter cost can reflect direct billing. The validation report estimates uncached GPT costs separately using the configured token rates. Judge calls are shared through a cache. No local serving cost or production latency is inferred from these runs.
