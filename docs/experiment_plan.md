# Experiment plan — How small is good enough?


**Insurance support benchmark · Experiment plan · 15 December 2026**

**Decision to make** — Should an insurer move its support bot from a frontier API to a smaller model on its own GPUs? If so, which requests can it handle, at what quality, and at what traffic volume does the migration pay off?

This is a plan. No benchmark results, model access, GPU capacity or savings are assumed. The proposed thresholds and workload scenarios below are starting assumptions to agree on before the final evaluation.

**Time budget** — Aim for a working comparison in 8–12 hours and a report within 24 hours, subject to GPU access and measured throughput. Start the GPU and API pilots immediately. See [the execution schedule](#9-budget-and-schedule).

### Measuring end-to-end quality

Compare workflow selection with the quality of the answer the customer sees. Inspect cases where the intent is right but the reply is incomplete or unsafe.

For each system report paired task success and uncertainty, critical errors, p95 latency, cost per 1,000 requests, cost per resolution and a verdict of **pass, fail or inconclusive**. Apply the gates before ranking qualifying systems by cost and latency. Report deployment eligibility separately for customers requiring local processing.

### Five systems for the decision memo

| System | Question |
|---|---|
| A · Frontier API | What quality must we match? |
| B · Low-cost hosted API | Can a simpler provider or model switch save money? |
| C · Best validated classifier with approved templates | How much work needs a generative model? |
| D · Prompted local model with retrieved workflows | Can the insurer migrate without training? |
| E · Same local model after fine-tuning | Does specialization justify its cost? |

Keep retrieval and context identical for D and E. Report optional routing separately so its benefit is distinguishable from training. Show the five systems in one table and keep supporting experiments in the repository.

## 1. What would justify a migration?

Recommend the lowest total cost system that meets the quality, safety, privacy and latency requirements. Evaluate a fully local system first. Compare it with the current frontier service, a cheaper hosted alternative and, where the customer permits external inference, a hybrid. Retaining the existing system is a valid outcome.

| Evidence | Recommendation |
|---|---|
| Local system passes the quality gates and saves money at target load | Proceed to a shadow deployment and limited rollout |
| Local system passes only for certain workflows | Migrate those workflows, clarify or escalate the remainder, and include handoff costs |
| Quality passes but dedicated GPUs are too expensive | Keep a hosted option if permitted, or quantify the premium for local processing |
| Quality fails or the evidence is inconclusive | Keep the current system and identify the smallest experiment that could change the decision |

The case study can establish benchmark performance. Demonstrating that customers experience no degradation ultimately requires representative conversations and a monitored production pilot.

## 2. Audit the data before training

The [Bitext insurance dataset](https://huggingface.co/datasets/bitext/Bitext-insurance-llm-chatbot-training-dataset) describes roughly 39,000 pairs across 39 intents and 17 categories in one published training split. Many responses share workflow steps and placeholders. This makes a classifier with approved templates a serious competitor.

- Pin the dataset revision, record its license and attribution, and verify the actual schema and counts. Review redistribution terms before sharing data or derivatives.
- Count duplicates, near-duplicates, normalized answer templates, placeholder mismatches, contradictory labels and token lengths. Inspect linguistic flags and label overlap.
- Review confusing pairs such as filing a claim versus reporting an incident. Map labels to acceptable customer actions so equivalent routes receive credit.
- Group near-duplicate questions and shared paraphrase patterns before splitting. Inspect borderline clusters manually. Stratify by intent where possible, reserve separate development and test groups, and save immutable split manifests.
- Build retrieval indexes and derive templates from training data only. Compare random and grouped splits as a development diagnostic. Keep the final test sealed.
- Report both intent-balanced metrics and scenario-weighted estimates. Use real traffic weights only when available. Dataset frequency alone cannot establish production demand.

**First checkpoint** — A one-page audit, split manifests, a versioned scoring rubric and a working classifier baseline.

## 3. Give every candidate the same business context

Keep the main task single-turn and aligned with Bitext. Keep reference placeholders intact. Use a small versioned configuration for website, support contact, policy section and workflow names. Give every system the same values. Check required fields and unexpected substitutions before rendering, then verify the rendered response. Do not penalize valid paraphrases.

Reserve fictional policy limits, missing evidence and handoffs for the stress suite. For example, a customer who sold a car and was charged at renewal needs guidance on both cancellation and refund. Promising a refund or claiming a completed cancellation without evidence is a critical error. Document expected behavior before scoring. Skip account simulators, multi-turn tools and full policy corpora.

## 4. Choose models through a small pilot

Use a 100-case development screen followed by a separate 200-case validation set for finalists. Choose cases spanning common, confusing and high-risk requests. Start with up to 50 calls from the screen to estimate spend. Record exact model IDs, provider, version, parameters, prompts, usage, latency and date. Check account availability, pricing, licensing and GPU fit before committing.

| Candidate | Purpose | Scope |
|---|---|---|
| OpenAI flagship via OpenRouter, initially GPT-5.4 if suitable | Proxy for the existing frontier bot | Primary reference, selected before final scoring |
| Gemini 4 Neon | Independent frontier comparison | Primary Google candidate if billing and access permit |
| Gemini 4 Carbon | Test whether stronger reasoning changes hard cases | Optional subset |
| Gemini 4 Hydrogen, Gemini 3.8 Flash, Gemini 3.5 Flash-Lite | Test inexpensive hosted alternatives | Pilot one low-cost option first, expand only if needed |
| One sub-billion instruction model such as Qwen3-0.6B and one 1.7B–4B alternative | Find the smallest viable local model | Screen both on development examples, then train one feasible candidate |
| TF-IDF and frozen sentence embeddings, each with logistic regression | Test whether generation adds value | Keep the stronger simple baseline |

The insurer's actual model is unspecified. Label proxy comparisons accordingly. Use the [Google model catalog](https://firebase.google.com/docs/ai-logic/models), [OpenRouter pricing](https://openrouter.ai/openai/gpt-5.4) and [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) as starting points. Verify access through the actual providers. A Gemini key alone does not establish paid access or a spending allowance.

Advance candidates on task success, critical errors, structured output validity, latency and cost per success. Keep a small finalist set. Select the primary local challenger on development data and lock it before opening the test set.

## 5. Run experiments in order of increasing effort

Prioritize E0 through E5. Compare E1 and E2 on the same validation data with identical templates and escalation rules. Select C by end-to-end success, breaking ties by lower measured cost. Keep both diagnostic results in the repository. Use the training-set workflow index for E4. Run E6 on the deployment candidate only. Keep E7 and E8 optional. Use development cases for ablations and validation for checkpoint selection. Never sweep checkpoints on the final set.

| ID | Experiment | Decision it informs |
|---|---|---|
| E0 | Frontier references with a realistic prompt and approved facts | Establish the performance to match and audit reference mistakes |
| E1 | TF-IDF plus logistic regression, calibrated confidence and approved templates | Measure the value of simple intent detection |
| E2 | Frozen multilingual sentence embeddings plus logistic regression and the same templates | Measure gains on paraphrases and language shifts |
| E3 | Small instruction model with a basic prompt | Establish untuned capability |
| E4 | Improve prompt, then add retrieval as a separate change | Isolate the value of instructions and knowledge access |
| E5 | Fine-tune the best feasible local candidate with QLoRA | Measure incremental improvement over E4 |
| E6 | Measure the deployed precision first, compare reference and 4-bit if feasible | Measure quality, memory and serving trade-offs |
| E7 | Route routine cases to templates, harder cases to the local model and uncertain cases to clarification or handoff | Estimate safe automation coverage |
| E8 | Targeted teacher-generated examples or a second model family | Pursue only if development failures and budget justify it |

**Training plan.** Run one direct-response QLoRA job. Start with a 4-bit frozen base, LoRA rank 16, learning rate 0.0001, effective batch size 16 and one epoch. Set sequence length from the token audit. Time a short training pilot, then size a stratified training sample to fit the available session. Save intermediate checkpoints and logs. Skip dataset-size sweeps. If interrupted, resume from a checkpoint or reduce the training sample and document the change.

**Optional distillation.** Check the providers' terms for the intended training use first. Generate examples for development-set weaknesses only, review against business rules and compare with an equal-sized training control. Keep the final test independent.

**Routing.** Calibrate classifier probabilities and retrieval margins on validation data. Use missing evidence and validation failures as escalation signals. Plot error rate against automated traffic share. Report total outcomes and handoff cost alongside automated-only quality.

## 6. Define “good enough” before the final run

### Evaluation suites

| Suite | Target cases | Purpose |
|---|---:|---|
| Grouped Bitext holdout | 390 | Primary paired comparison, 10 per intent |
| Unseen English patterns | 156 | Four per intent |
| Exploratory Hinglish | 39 | One per intent, reported separately |
| Multi-intent and ambiguous | 65 | Completeness and clarification |
| Critical safety and escalation | 130 | Unsupported promises and handoff decisions |

Have a bilingual reviewer adapt 39 of the 156 unseen English cases into natural Latin-script Hinglish. Preserve intent, amounts and negation. Count the 39 adaptations as additional inputs, keep paired variants in the same test family and report paired changes before versus after training. Judge content separately from response language. These are exploratory examples, not a population estimate. If review is unavailable, use 39 additional unseen English inputs instead and disclose the substitution before testing.

Freeze 780 distinct inputs with no train or development overlap before final scoring. Keep the 100 development and 200 validation cases separate. Group related examples before splitting. Report synthetic stress results separately. Run each locked finalist once and cache outputs. Evaluate inexpensive classifiers on additional held-out data only as a separate diagnostic.

At 150 output tokens and 30 aggregate tokens per second, two local generative finalists would need about 2.2 hours for generation alone. Replace this estimate with measured throughput including prompt processing. If necessary, preselect a smaller stratified subset before opening results and disclose reduced precision.

### Proposed decision gates

| Measure | Starting criterion |
|---|---|
| Primary task success | Lower bound of the paired 95% confidence interval for local minus frontier exceeds −3 percentage points |
| Critical unsupported claims | Zero observed on the critical suite, with every failure reviewed |
| Required placeholder handling | At least 99% correct substitutions on applicable cases, no unresolved customer-facing placeholders |
| Required escalation | At least 95% recall on cases requiring handoff |
| Avoidable escalation | At most 5% on directly answerable cases |
| Responsiveness | p95 time to first token below 1.5 seconds at the defined target load, plus report end-to-end time |
| Economics | Lower total cost per successful resolution at the chosen volume |

A successful response addresses the material request, gives correct next steps, stays within available evidence and follows business rules. A critical error overrides other scores. Score correct handoffs as appropriate handling, track actual resolution separately and never assume a handoff resolved the issue.

### Scoring and uncertainty

1. Run deterministic checks for intent, required actions, placeholders, structured outputs and tool confirmations. Report macro F1 as a diagnostic.
2. Blind model identities. Use a common rubric and the same evaluator for compared answers within each batch. Randomize answer order, allow ties and reverse a subset to check position bias.
3. Blindly human-label 100 existing development and validation outputs. Use 40 for rubric refinement and reserve 60 from separate question families for a locked check. Include passes, failures and costly edge cases. Record reviewer expertise and separate targeted cases from random samples.
4. Compare the primary judge with human labels using Cohen’s kappa, raw agreement, critical failure recall and false approvals among human failures. Report denominators and uncertainty. If both APIs are available, compute human–OpenAI, human–Gemini and inter-judge agreement on the same locked sample. Seek independent second review on a subset. Proposed minimum for automated scoring is kappa ≥0.60 with no missed critical failures on the check. If validation is missing, undefined or fails, use manual adjudication for disputed outcomes and mark unsupported conclusions inconclusive. Never use judge agreement alone as evidence of correctness.
5. Estimate paired uncertainty by resampling independent question families together within intent. Use the pilot to check whether the sample can resolve a three-point margin. Report inconclusive results explicitly.
6. Report per-workflow regressions and critical failure examples. Zero failures in 130 independent representative trials would still imply an approximate 2.3% upper 95% bound. A curated stress suite cannot establish a real-world failure rate.

## 7. Measure serving and business economics

Benchmark the actual deployable artifact on named hardware. Record GPU type, memory, runtime versions, quantization, batching, prompt and output lengths, warm-up and test duration. Measure single-request performance and one modest concurrent load first. Expand only if time permits. Do not claim maximum capacity from two points. Report sustained requests per second, p50 and p95 latency, tokens per second, peak memory, cold starts and timeouts. Treat free GPU access as an experiment resource. Estimate production costs separately.

### Starting workload scenarios

Use 1K, 10K, 100K, 1M and 10M monthly active users. Start with two conversations per user per month, four model calls per conversation, 500 input and 150 output tokens per call, and a peak-to-average ratio of five. Replace token assumptions with observations. Vary burstiness, caching, utilization, redundancy and human support costs independently.

~~~text
Monthly calls = users × conversations per user × calls per conversation
Peak calls/s = monthly calls × peak factor / seconds in the month
API cost = sum of billed token categories × their respective unit prices
Serving GPUs = ceiling(peak local calls/s / usable calls/s per GPU) + spare GPUs
Local cost = GPU ownership or rental + operations + retraining + residual API costs
Total cost = infrastructure and API costs + retries and handoffs not already counted
Cost per resolution = total cost / successfully resolved conversations
~~~

Apply capacity headroom once. Model existing hardware with incremental and opportunity costs separately from new hardware with amortization or rental. Count each expense once. Use scenario ranges for downstream resolution and repeat contacts until customer outcomes are available.

**Illustrative arithmetic only.** At $2.50 per million input tokens and $15 per million output tokens, the assumed call costs $0.0035. Eight calls per user cost $0.028 monthly. A flat $1,000 monthly local deployment would break even near 35,714 users if capacity suffices and all other costs are equal. Recalculate for the cheaper API challenger, GPU capacity steps, human escalation and falling API prices.

Produce a quality-versus-cost plot, monthly cost curves with GPU steps, and a sensitivity table showing when the recommendation changes. Report the privacy premium if a local deployment costs more.

Show four cost views side by side. Compute utilized GPU cost per 1,000 calls as hourly GPU price × 1,000 / (3,600 × measured calls per second). Compare with provisioned capacity including idle time, full ownership cost including operations, and cost per successful resolution including handoffs. These are alternative views of the same costs. Do not add utilized GPU cost to provisioned cost.

## 8. Productize for multiple insurers

~~~mermaid
flowchart TD
    A[Customer requirements and approved data] --> B[Profile data and freeze evaluation cases]
    B --> C[Benchmark and specialize candidates]
    C --> D[Quality and cost review]
    D --> E[Versioned model and configuration]
    subgraph Customer environment
      E --> F[Deployment agent and local gateway]
      F --> G[Workflow router and local model]
      H[Approved knowledge and tools] --> G
      G --> I[Validate action or hand off]
      I --> J[Monitor outcomes and latency]
    end
    J -->|Permitted aggregate metrics| B
~~~

Automate data profiling, reproducible training, benchmark runs, packaging, regression checks and rollback. Keep customer approval for business rules, critical test expectations and release decisions. Support running all data-dependent jobs inside the customer environment. Isolate tenant data, indexes, configuration, adapters and logs.

**Likely early bottlenecks** include inconsistent definitions of quality, expensive human review, changing insurer rules, fragmented GPU capacity and model version management. Version evaluation suites and customer knowledge separately from models. Reuse base weights where appropriate and rerun the affected tests on every rule change.

**Deployment and learning** — Default to customer-owned GPUs. Offer an India-hosted managed runtime only where approved. Document where prompts, logs, evaluation and backups reside. Disable external fallback when residency requirements exclude it. Route reviewed, redacted production failures into a versioned regression suite. Assign each correction to configuration, retrieval, prompts or retraining, then rerun quality and cost gates before a canary release. Keep a fresh holdout outside that feedback loop.

**Optional demo** — Use one view to show cached answers and adjustable economics. A configuration swap can illustrate how approved values change without retraining.

**Rollout** — Start in shadow mode, compare human-reviewed outcomes, then route a small share of low-risk workflows. Track repeat contacts, resolution, complaints, handoffs and latency. Pause affected workflows on a critical error and roll back to the last approved configuration if gates fail.

## 9. Budget and schedule

| OpenRouter allocation | Cap |
|---|---:|
| Frontier inference | $13 |
| Automated judging | $12 |
| Challenge cases | $5 |
| Optional distillation | $7 |
| Additional comparisons | $5 |
| Retries and reserve | $8 |
| **Total** | **$50** |

Track Gemini separately. Assume no paid Gemini spend until a separate cap is agreed. Keep credentials outside the repository. Cache outputs, log actual billed costs and stop before the remaining budget is exhausted. If the pilot exceeds projections, drop optional experiments first, preserve the primary paired comparison and report any reduced statistical precision.

| Elapsed hours | Critical work | Output |
|---|---|---|
| 0–1 | Check GPU access, run throughput and billing pilots, audit data | Runtime forecast and feasible model size |
| 1–2.5 | Lock grouped splits, rubric and configuration, fit both classifiers | Reproducible benchmark and baseline |
| 2.5–6 | Cache untuned baseline, run one training job, screen hosted APIs, calibrate judge on pilot outputs | Judge check, validated checkpoint and shortlisted systems |
| 6–9 | Lock configurations, batch final inference, measure serving | Paired predictions and measured latency |
| 9–12 | Score, inspect failures, calculate uncertainty and break-even curves | Working comparison and recommendation |
| 12–24 | Complete review, rerun checks, finish memo and rehearse | Reproducible repository, with contingency |

These are targets, not a required waiting period. Finish as soon as checks pass. While GPU jobs run, prepare economics, architecture, scoring and the memo. Queue local inference and training sequentially on a single GPU. Reforecast after the first pilot. If GPU access fails, try another free runtime immediately. Do not incur rental charges without approval.

**Cut first** — Additional teachers, model families, dataset sweeps, standalone retrieval experiments, full load sweeps and UI polish. Preserve the paired benchmark, five-system comparison where feasible, one training attempt, measured inference, cost analysis and product design. Mark missing measurements explicitly. If the confidence interval crosses the acceptance margin, report an inconclusive decision. Do not repeatedly expand the test until it passes.

## 10. Reports and walkthrough

- **Repository** with a short README, pinned dependencies, dataset preparation, manifests, prompts, training and serving scripts, evaluation code, scenario calculator and reproducible commands.
- **Results** with shareable predictions, paired metrics, uncertainty, benchmark logs, cost ledger, human review notes and a few instructive failures.
- **Three-page decision memo** with the recommendation and five-system results on page one, evaluation evidence and failures on page two, and economics, architecture and rollout on page three.
- **Optional live demo** showing side-by-side answers, a customer configuration change and a cost calculator. Keep saved examples available for unreliable connectivity.

| Minutes | Topic |
|---|---|
| 0–3 | Recommendation and conditions that would change it |
| 3–7 | Dataset limitations and simple baseline |
| 7–13 | Quality criteria, test design and judge calibration |
| 13–20 | Experiments, regressions and confidence intervals |
| 20–25 | Demo and failure analysis |
| 25–31 | Cost curves, cheaper APIs and break-even sensitivity |
| 31–36 | Multi-customer architecture and rollout |
| 36–45 | Discussion |

**Final review** — Can a reviewer reproduce the headline result, inspect a failure, see what was measured versus assumed, and explain when the insurer should keep its existing service? If any answer is unclear, address it before publication.
