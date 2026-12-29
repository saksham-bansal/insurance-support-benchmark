# Phase B · Workflow fine-tuning

**Yes, on these 200 Bitext validation questions.** The model chose the right workflow and gave an answer accepted by the automated grader on 195 questions after training, up from 154. Fine-tuning turned 42 failures into passes and one pass into a failure. Both versions passed 153 questions and failed four.

| Check | Original | Fine-tuned | Gain in percentage points |
|---|---:|---:|---:|
| Correct request type against dataset label | 171/200 (85.5%) | 196/200 (98%) | 12.5 |
| Answer accepted by automated grader | 167/200 (83.5%) | 197/200 (98.5%) | 15.0 |
| Both on the same question | 154/200 (77%) | 195/200 (97.5%) | 20.5 |

## How we measured it

Each question went through the same 4-bit model twice. We switched the trained adapter off and on, keeping the full 39-workflow prompt and generation settings identical. We verified the input and adapter checksums and every question ID. No validation ID appeared in the 624 training examples. All 400 responses finished normally. Two original replies used plain text instead of the required JSON. They counted as failures. The Qwen4 35B A3B judge compared the other 398 replies with the question and reference answer without seeing which version produced them. Grading cost $0.00745. Two cached replays reproduced identical aggregate results.

## What went wrong on the five remaining questions

- On two questions about claims, the model selected the wrong workflow and failed the answer check. In one case it explained how to file a new claim when the customer wanted to track an existing one.
- It recognized a customer-service request but suggested calling when the customer asked to email.
- Twice, it confused making a payment with finding payment methods. The grader accepted both replies despite the label mismatch.

## What this tells us

The model learned to select familiar replies for new wording. It produced 52 distinct answers, and 182 of 200 matched a training reply word for word. This can be useful for standardized support. The experiment leaves open whether a simpler classifier with the same templates would do as well. Compare those systems next, especially on requests with multiple needs or explicit constraints.

The fine-tuned replies omitted at least one reference placeholder on 55 questions and added one on 18. Those counts can overlap. A wording difference can change placeholders, so inspect the differences before treating them as errors. The automated judge flagged no critical failures, but human calibration and dedicated safety checks remain outstanding. These validation scores do not establish production accuracy. The final test remains sealed.

[Aggregate counts and paired tests](../results/validation/phase_b.json)

## Earlier pilot history

**Two-update pilot completed on a Tesla T4.** [Training log](../results/training/phase_b_pilot.json). In the pilot, 9,830,400 adapter parameters were trainable (0.2332%). Two disjoint batches of 16 examples took 328.26 and 335.24 seconds. Mean losses were 0.9867 and 0.8899, and gradient norms were 2.7454 and 2.1770. Peak allocated memory was 6.09 GiB. Colab used 0.31 compute units during setup, training and reload. Zero sessions remained. There were no paid inference calls.

The saved second adapter matched all 160 tensors from the resumable state. Its SHA-256 in Colab and Drive was `cb3930cc4fc88f06b5444b76036c9489dd8ff8e3ba0fe4545e0d6bc533f75fd2`. Reloading the adapter on a freshly loaded NF4 base changed teacher-forced loss on training row 130 from 0.64673 to 0.27878. These are functional checks. The batches differ and the reload example was seen during training. No generalization or accuracy claim follows.

**Precision correction.** The original pilot selected BF16 because the default PyTorch support query counted emulation. On the T4 the explicit native BF16 query returned false. At the observed pace, 39 updates would take approximately 3.59 hours excluding overhead. Other contributors include the fallback attention implementation. No speed improvement has yet been measured. Retain the original checkpoint in Insurance-Phase-B/eaca6d0125576c8b for reproduction. The new trainer chooses FP16 on T4, keeps its state separate under native-v2 and refuses a resume across precisions. Run a fresh two-step timing and stability check before committing to 39 steps.

## What the model will learn

The question and all 39 workflows use the same format as Phase A. The only supervised text is a JSON object with the training intent and a concise authored answer, followed by the end-of-turn token. The loss uses only the final prediction positions so the 4B model does not materialize vocabulary scores for every catalog token. No practice labels or held-out answers enter the targets.

A feasibility check of the raw training responses found only 30 intents with even one answer under 110 whitespace-delimited words using only known placeholders. That check does not establish semantic correctness. We instead wrote [39 response patterns](../prompts/training_answers.txt) against the existing catalog and substitute a product section on applicable workflows. These are experimental instructions without insurer approval. The prompt itself was informed by earlier development observations.

The [manifest](../results/dataset/phase_b_manifest.json) fixes 16 questions per intent, 624 training rows from distinct normalized families and 59 unique targets. Exclude conflicting family labels, very short inputs, chat control markers and explicit renew mentions in the cancellation class. The original split and catalog are checked by hash. The small set is for a first time-bounded attempt, not a size optimum. Repeated targets may reward template memorization. Keep the classifier plus product-aware template baseline.

## Reproduce

From the repository root after the quick setup, use the existing frozen environment.

~~~bash
source scripts/configure_environment.sh
.venv312/bin/python -m insurance_eval.phase_b
.venv312/bin/python -m insurance_eval.colab_train
.venv312/bin/python -m unittest discover -s tests
~~~

The generated private notebook is runs/Insurance-Phase-B.ipynb. It embeds training data and the contents of scripts/train_phase_b.py. Regenerate after code changes. Never publish the raw notebook in Git. On this Mac the following optional CPU test used an isolated environment.

~~~bash
unset UV_PROJECT_ENVIRONMENT
.tools/uv venv --python .venv312/bin/python .venv-phaseb
.tools/uv pip install --python .venv-phaseb/bin/python torch==2.10.0 transformers==5.5.4 accelerate==1.13.0 peft==0.19.1
.venv-phaseb/bin/python scripts/check_phase_b.py
~~~

All 624 targets round-tripped with the pinned Qwen3.5 4B tokenizer. Maximum combined length was 1,441 tokens including the end marker, maximum answer 67. A tiny randomly initialized two-layer Qwen model on synthetic token IDs verified equivalence with prompt-masked cross-entropy, an actual LoRA parameter update and adapter save/reload. This does not test CUDA, bitsandbytes or downstream quality.

## GPU pilot and decision

1. Select a T4. The notebook requires the owner to authorize a Google Drive mount to persist checkpoints. This can expose Drive files to notebook code. Review code and use a trusted private runtime. No API keys required.
2. Keep STEPS at 2 for the first run. Qwen3.5 4B uses the same revision as Phase A, NF4 double quantization, rank 16 adapters on attention projections, learning rate 0.0001, one question per microbatch and 16 accumulated gradients. Precision depends on the GPU. Check peak allocated memory, finite loss, nonzero gradient norm and seconds per step. Training loss cannot establish response quality.
3. Inspect the saved metrics and adapter files under MyDrive/Insurance-Phase-B/native-v2/eaca6d0125576c8b. The trainer saves optimizer, scaler, adapter and RNG state after update one, every fifth update and the requested endpoint. Resume only with the same trusted environment, code and input digest. Confirm Drive synchronization before releasing the GPU. To finish the single epoch after the pilot, set STEPS to 39 and rerun the last cell. Use a new output folder if settings change.
4. Reload the adapter and validate against the same quantized base on the 200 validation IDs, matching prompts, generation settings and precision. Keep the original FP16 screen separate. Measure answer and routing errors, safety, placeholder fidelity, throughput and cost. Maintain a sealed final holdout.


## Matched validation

Generate the separate notebook with `.venv312/bin/python -m insurance_eval.phase_b_validation`. It requires the native-v2 step 39 adapter. It loads one quantized model and switches the adapter off and on for the same 200 validation IDs. Only the question and full prompt are embedded for prediction. Each pair of batches saves to validation-39.json. Check the input and adapter digests before scoring. The completed validation run took about 40 minutes in the final Colab cell, including loading. All 400 generations ended normally. The final test remains sealed.

## Native FP16 pilot

[Two updates](../results/training/phase_b_fp16_pilot.json) on the same T4 model type and 32 training examples took 242.76 seconds compared with 663.51 seconds in the BF16 pilot, excluding initialization and checkpoint writes. The observed 2.73× speed ratio is specific to these two sessions. Both gradients were finite, peak allocation was 6.09 GiB and all 160 saved adapter tensors matched the resume state. The second adapter SHA-256 was `915a65039d2dd57b3b9e82ca636a541a0cd79c28029f390d7d5af6975ae530ba`. Continue from this state with STEPS set to 39 in the training cell, then run the checkpoint check cell.

## Validation scoring

Use the final adapter SHA-256 from the independently verified step 39 file. The grader checks the shared input digest and exact ID coverage before calling the existing judge. It rejects incomplete grades for usable responses. Invalid outputs cannot pass. The paired table compares changes on individual questions with two-sided exact McNemar tests. These are exploratory diagnostics on validation data.

~~~bash
source scripts/configure_environment.sh
export PILOT_IPV4=1
export ADAPTER_SHA256=7914938cd651e6fabc2758a9d827cdedce426c5b4366ac403fe78ea9b9a1e8b5
.venv312/bin/python -m insurance_eval.grade_phase_b runs/validation-39.json --adapter-sha256 "$ADAPTER_SHA256"
~~~

This replays cached grades. Add --live only on an authorized billing run.

## Completed FP16 training run

[Full training metrics](../results/training/phase_b_fp16_epoch.json) cover all 39 consecutive updates, 16 examples per update, one pass over 624 examples. The first two records match the pilot exactly. Summed update time was 77.70 minutes on the Tesla T4, excluding initialization and checkpoint writes. Peak allocated memory was 7.01 GiB. Every reported loss and gradient norm was finite and positive.

Colab verified all 160 saved adapter tensors against the resumable state. The independent Drive checksum for the 39,343,632-byte adapter matched the logged SHA-256 `7914938cd651e6fabc2758a9d827cdedce426c5b4366ac403fe78ea9b9a1e8b5`. Training loss on the last batch was 0.01272. With only 59 distinct target replies this could reflect memorization. Use the paired validation results to assess generalization.
