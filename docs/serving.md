# Serving and economics for insurance support

## Current calculator · 585 routine benchmark requests

Of 585 requests, 519 went to templates, 41 to a model, 18 to people and seven to clarification. The calculator prices the exact token counts for those 41 fallback IDs and the full set of 585. Each standalone GPU system generates on every request. The local fallback systems generate only on the 41. All costs below are scenarios for one million incoming requests per month, with a 5× peak, 70% usable capacity, $0.50/hour, 730 hours and no spare GPU.

| Deployment | GPUs at batch four | Monthly generation cost |
|---|---:|---:|
| GPT-5.4 | 0 | $4,839.95 |
| Nano | 0 | $421.68 |
| Templates with nano fallback | 0 | $29.47 |
| Templates with GPT-5.4 fallback | 0 | $340.04 |
| Templates with original or tuned Qwen fallback | 2 | $730 |
| Original Qwen alone | 17 | $6,205 |
| Tuned Qwen alone | 16 | $5,840 |

The two local fallback scores come from replaying saved answers on identical routes. The later fallback audit compares saved GPT-5.4 answers on those same IDs. This price is a scenario without a live routed deployment. Rates use uncached input/output prices per million tokens of $2.50/$15 for GPT-5.4 and $0.20/$1.25 for nano. The tuned model at a steady arrival rate would need four GPUs ($1,460). A small shift in throughput can add a whole GPU. The speedup control is hypothetical. No reduction in latency follows automatically.

At $1 each, 393 additional human contacts per million requests would erase the hosted generation savings of the template and nano combination over nano alone. We do not know the difference in actual human contacts. CPU, staffing, training, operations and follow-up costs remain outside the calculator. Eight requests per customer is an editable assumption.

Current cost inputs and estimates live in `results/final_test/audit.json` and `results/serving/final_costs.json`. The older `economics.json` and `sensitivity.json` preserve the validation experiment. See `docs/evidence_audit.md` for independent replay instructions.

---

## Historical validation experiment · 200 questions

The remaining sections describe the earlier router and its 9% fallback mix. Use the table above for the final routine workload.

## What the T4 delivered

We ran the same 20 questions four ways. All 80 timed generations finished within the token limit. The 95th percentile (p95) estimates the slow end of the response times. Each row below uses 20 single requests or just five batches of four. These are exploratory measurements.

| Qwen configuration | Requests per second | First token p95 | Complete batch p95 | GPUs at 1M calls/month | GPU + API per month |
|---|---:|---:|---:|---:|---:|
| Original, one at a time | 0.105 | 1.52 s | 11.54 s | 3 | $1,095 |
| Original, four at once | 0.162 | 5.00 s | 25.43 s | 2 | $730 |
| Fine-tuned, one at a time | 0.104 | 1.58 s | 11.26 s | 23 | $8,433 |
| Fine-tuned, four at once | 0.181 | 5.40 s | 22.92 s | 13 | $4,783 |

The two deployments give Qwen different jobs. Original Qwen handles the 9% that templates cannot cover. Fine-tuned Qwen replaces the templates on 84.5% and still sends 9% to nano. That difference in workload explains most of the cost gap. Both reserve 4% for humans and 2.5% for clarification. The 20 timing questions sample routine validation traffic, so throughput on the actual routed subsets could differ.

Batching completed more requests per second but made each customer wait longer. None of the measured p95 values met the 1.5-second first-token target. That token may only open a JSON object. Network delay, queueing and time spent filling a batch would add to the wait.

## When local hosting could win

At a peak five times the average and 70% usable capacity, neither local deployment reaches the throughput required to beat nano alone at any volume under the default assumptions. For example, 90,000 local requests per month need 0.171 requests per second at peak. One T4 at batch four provides about 0.114 usable requests per second, so we budget for two.

With perfectly steady traffic, one T4 could cover that fallback workload for $365 a month. At $0.25 per GPU-hour, two could also cost $365. Both scenarios beat nano alone by about $57 at one million requests, leaving little room for operations. Templates plus nano still cost about $38. A first break-even point can reverse when another GPU becomes necessary.

## Measured CPU routing

On the arm64 Mac, one warm ONNX Runtime process with three intra-op threads processed 200 messages serially after ten warm-ups. The median was 3.68 ms and p95 was 4.92 ms, about 268 requests/second in this microbenchmark. Encoder initialization took 0.38 seconds. This includes tokenization, embedding, both classifiers, routing rules, and rendering for template routes. It excludes training, network, queuing, fallback generation and human handling.

Single-request inference changed five destinations relative to offline batched inference. All workflow labels stayed the same. The quantized encoder can be sensitive to batch composition. Pin the serving batch configuration and recheck routes before freezing the evaluation. The live-style path selected 169 templates, 18 model calls, eight referrals and five clarifications. Reusing corresponding cached Qwen grades gives 186/200 joint passes for template plus nano, 184 for tuned plus nano and 183 for template plus original Qwen. The earlier two-judge audit covers the original batched paths. These single-message results use only the original Qwen judge.

A separate proposed guard for unauthorized activity, individual coverage decisions and direct contract changes caught the three known misses and matched one routine validation item. It is separate from the timed policy. This is a regression check on exposed cases. Independent verification is outstanding.

## Estimated monthly generation spend in USD

| Incoming calls | GPT-5.4 | GPT-5.4 nano | Templates plus nano |
|---:|---:|---:|---:|
| 1,000 | 4.81 | 0.42 | 0.04 |
| 10,000 | 48.14 | 4.22 | 0.38 |
| 100,000 | 481.39 | 42.24 | 3.81 |
| 1,000,000 | 4,813.94 | 422.43 | 38.08 |
| 10,000,000 | 48,139.38 | 4,224.32 | 380.79 |

The hybrid uses the 18 selected calls' recorded 23,691 input and 2,302 output tokens at configured prices of $0.20 and $1.25 per million. Full API estimates use recorded validation lengths. These are uncached scenarios at a fixed routine mix. There is no invoice reconciliation. The machine-readable model also includes eight calls per monthly active user. Turns, CPU, uptime, data transfer, support and integration are separate expenses. Resolution is unknown. At $1 per additional human contact, an increase of only 0.0384 percentage points erases the hybrid's generation savings over nano. At one million calls, 1% extra contacts cost $10,000.

At an illustrative $0.50 per GPU-hour, 730 hours costs $365 monthly before operations. One GPU would need about 864,045 calls per month to offset nano spending at equal quality with zero other costs. The local option uses original Qwen on 9% of calls. With a 5× peak and 70% usable capacity, it needs at least 0.211 local generations/s per GPU to compete at scale. The tuned hybrid runs Qwen on 84.5% and retains nano costs. It needs 2.181 generations/s. These are necessary throughput floors before rounding, redundancy and latency checks. They do not establish break-even.

## Reproduce

To rebuild the calculator offline with the project dependencies installed, run the following from the repository root. In a clean checkout the calculator uses the verified aggregate in `results/serving/t4_summary.json`. A local timing log takes precedence and must pass all checks.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.economics
.venv312/bin/python reports/build_serving.py
node reports/check_serving.mjs
~~~

To repeat the measurements after Phase C, from the repository root with local model files and private run caches available, run the following.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.phase_c --version v3
.venv312/bin/python -m insurance_eval.cpu_benchmark
.venv312/bin/python -m insurance_eval.escalation_guard
.venv312/bin/python -m insurance_eval.serving
~~~

Run runs/Insurance-Serving.ipynb on a T4 with the Phase B Drive folder mounted. It verifies the adapter hash and pinned revision. NF4, FP16 compute, greedy decoding and 320 output tokens match validation. Each of four conditions gets a warm-up batch and the same 20 validation questions. The first-token timer includes prompt processing and stops at the first synchronized generation callback. The full timer stops after batch decoding. Batch size four models simultaneous arrivals and returns the whole batch together. Five batches give a noisy p95. There is no HTTP server or timeout policy. Model load includes downloads where necessary. Peak allocated memory excludes driver reserves. Each batch checkpoints separately. If interrupted, rerun with the same GPU type and package versions.

Retrieve serving-v1.json from the checkpoint folder into runs/ and replay insurance_eval.economics. Only a verified complete run can populate the GPU section. Provisioning uses ceiling of peak local requests/s divided by usable service rate. Busy and provisioned cost are alternative views. See results/serving for aggregate files.
