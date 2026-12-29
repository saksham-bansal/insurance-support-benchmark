# Phase A · Small model screening

Each system saw the same 100 shuffled Bitext development IDs, the full system prompt with 39 workflows and just the question in the user message. No retrieval, training, reference answers or predicted intents entered the candidate prompt. The final test remains sealed.

| OpenRouter system | Valid JSON with both fields | Exact intent on valid outputs | Answer passed | Both correct and passed | Median seconds |
|---|---:|---:|---:|---:|---:|
| Ministral 3B | 90 | 83 | 85 | 80 | 0.65 |
| Llama 3.2 3B | 100 | 76 | 82 | 67 | 1.03 |
| Gemma 3 4B | 91 | 75 | 73 | 64 | 1.33 |
| Liquid LFM 3 1.7B | 0 | — | — | — | 1.56 |
| Liquid with extra reasoning budget | 80 | 73 | 77 | 71 | 5.96 |

All counts use 100 requested cases. We require a completed JSON object containing nonempty intent and answer strings. The judge sees the answer alone alongside the question and reference. For example, five of Ministral's 85 accepted answers had a different intent label. Only 80 met both checks. Ten responses lacked a usable pair of fields. The uncalibrated automated judge cannot establish safety or human satisfaction. Placeholder differences are diagnostic flags, including some empty responses. Check critical workflows manually before selecting a model.

The main run allowed 320 output tokens with provider defaults for sampling and requested JSON mode. Providers may implement formatting differently. Liquid required reasoning and exhausted all 320 tokens every time. The separate 2,048-token sensitivity run was added after observing truncation. Its 20 unfinished generations stayed ungraded. Rate-limited Llama requests were retried. No network failures were scored. Hosted timings include network and provider overhead and exclude grading and retry delays.

The incremental OpenRouter ledger recorded $0.07052328 across 500 generations and 361 new judging requests, including the extended run. Identical judge inputs reuse cached verdicts. Amounts in the aggregate JSON are generation only and reflect observed caching. These are development costs, unsuitable for forecasting self-hosting costs.

## Reproduce

After running the repository's quick setup, use the following commands from the root. Omit --live to replay existing cached calls without spending. A fresh paid run needs OPENROUTER_API_KEY or the configured local key file. Hosted outputs may change.

```bash
source scripts/configure_environment.sh
export PILOT_IPV4=1
.venv312/bin/python -m insurance_eval.phase_a --live
.venv312/bin/python -m insurance_eval.phase_a --systems liquid_extended --live
.venv312/bin/python -m insurance_eval.phase_a_report
.venv312/bin/python -m insurance_eval.colab_screen
```

Open runs/Insurance-Phase-A.ipynb on a free Colab GPU and run all cells. The generator embeds only the public development questions, IDs, prompt and immutable Qwen revisions. It uses greedy FP16 inference without thinking, four questions per batch and 320 generated tokens. Colab has no provider JSON enforcement. The GPU, PyTorch version and formatting constraints may affect comparisons across platforms. Save the downloaded phase_a_qwen.json in runs/ and grade locally.

```bash
.venv312/bin/python -m insurance_eval.grade_colab runs/phase_a_qwen.json --live
```

The importer checks prompt and case digest, model revisions and every ID before grading. Keep raw outputs and the billing database under runs/. Commit only the aggregates.

## Colab results and recommendation

Advance **Qwen3.5 4B** to blind review as the leading Qwen candidate. Keep Ministral 3B and GPT-5.4 nano as close comparisons. The table counts successes out of the same 100 development questions. “Both” requires an exact intent match and an automated answer pass on the same question.

| System | Usable | Exact intent | Answer passed | Both |
|---|---:|---:|---:|---:|
| GPT-5.4 | 100 | 95 | 100 | 95 |
| GPT-5.4 nano | 100 | 83 | 96 | 82 |
| Qwen3.5 4B | 100 | 86 | 91 | 81 |
| Ministral 3B | 90 | 83 | 85 | 80 |
| Qwen3.5 2B | 100 | 86 | 74 | 70 |
| Qwen3.5 0.8B | 76 | 48 | 33 | 23 |

4B and 2B identified the same number of intents. 4B produced more acceptable answers. On the combined measure, 63 questions passed for both models, 18 for 4B alone, seven for 2B alone and 12 for neither. The one-case differences between 4B, nano and Ministral cannot support a reliable ranking. The judge belongs to the Qwen family, which could affect cross-family comparisons. No model was trained during this screen.

For 4B, the judge accepted ten answers even though the model missed the exact intent. Review those before using labels to route customers. Five of nine judge failures cite omitted navigation or login steps (IDs 27448, 33614, 33275, 24781, 33204). Blind reviewers should check whether the omission actually prevents the task. Review the four other failures too, including confusion between comparing products and viewing existing policies. The 0.8B model had 21 truncations, three other unusable outputs and two critical flags. In case 5355 it directed a customer trying to reject a settlement to the accept button.

### Verification and spending

The Colab T4 ran all three pinned revisions. The private notebook output was used to retrieve the generated records after browser download failed. The reconstructed file matched the runtime SHA-256 digest `96f512431f9a31de8ea66666eebbee08627df77b83b7eabd67dd1788421c4c09`. The temporary cell was removed. The grader validated every ID and revision and the shared input digest matched the hosted screen. Cached grading reproduced [the aggregate report](../results/development/phase_a_qwen.json) byte for byte.

This run used 1.09 Colab units. The prior idle setup session was closed before this measurement. Zero sessions remained at shutdown. The 276 new OpenRouter judge calls cost $0.00563644. Combined with the hosted screen this brings the incremental Phase A API total to $0.07615972. Colab units are separate. No deployment latency or production cost can be inferred from these runs.
