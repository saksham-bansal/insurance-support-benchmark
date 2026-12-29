# Insurance support model migration

Can a smaller model on an insurer’s own hardware match a frontier API at a lower cost per resolved request?

[Executive memo for the web](reports/case_study.html) · [Decision memo PDF](reports/decision_memo.pdf) · [Markdown](docs/decision_memo.md) · [System design and diagrams](reports/system_design.pdf) · [Multi-tenant architecture](docs/architecture.md) · [Interactive diagram](reports/architecture.html) · [45-minute walkthrough](docs/walkthrough.md)

[Beginner learning guide PDF](reports/learning_guide.pdf) · [Guide source](docs/learning_guide.md) · Rebuild with ReportLab 4.4.3 using `python reports/build_learning.py reports/learning_guide.pdf`.

[Evidence audit and offline replay](docs/evidence_audit.md) · [Serving results and assumptions](docs/serving.md) · [Interactive cost calculator](reports/serving.html) (download and open locally)

[Final benchmark](docs/final_test_results.md) · [Qwen results](results/final_test/qwen.json) · [Local fallback replay](results/final_test/local_replay.json)

The benchmark covers 780 held-out questions. Under primary GPT grading, tuning lifted Qwen from 138 to 372 joint passes on 390 routine questions, while ambiguous passes fell from nine to one out of 65. See the memo for the rollout decision. Earlier development results below use different questions and grading.

Build the results table from checked-in aggregates with `python reports/build_final_results.py`. Run `python reports/build_case_study.py` to rebuild the offline article. With ReportLab 4.4.3 installed, run `python reports/build_memo.py memo.pdf` to export the four-page illustrated executive memo.

## Full catalog · 100 development questions per model

[Methods and cost caveat](docs/full_context.md) · [Complete results](results/development/context_comparison.json) · [System prompt](prompts/insurance_workflows.txt)

| Model | Top-three judge passes | All 39 judge passes | All 39 intent hits while answering | Separate intent-only hits |
|---|---:|---:|---:|---:|
| GPT-5.4 Nano | 95 | 96 | 83 | 78 |
| GPT-5.4 | 93 | 100 | 95 | 94 |

Both hosted models completed all 100 IDs for both tasks. The new prompt directly supplies all workflows without retrieval. The joint answer test permits clarification. The separate classifier must pick a label. GPT-5.4 gained seven automated passes and lost none. Neither the judge nor template substitutions have been validated by a human. The runs are developmental. Provider-side BYOK usage makes request-level platform costs incomplete.

## Original retrieval pilot · 100 questions

[Inspect aggregate results](results/development/pilot.json) · [Reproduce the pilot and blind review](docs/development_pilot.md)

| System | Matching intent | Preliminary judge passes |
|---|---:|---:|
| MiniLM and one template per intent | 99 | 84 |
| MiniLM with product matching | 99 | 97 |
| GPT-5.4 with three retrieved workflows | 90 | 93 |
| GPT-5.4 Nano with the same workflows | 94 | 95 |

The product rule changed 18 answers while keeping every intent prediction fixed. It was developed after inspecting errors. Ratings come from one uncalibrated Qwen judge on development traffic. The two hosted models pick from a restricted list or ask for clarification. These figures cannot establish production superiority. The pilot used $0.31219 of OpenRouter credit including grading. Local compute costs are outside that figure.

## Earlier routing validation · 200 different questions

Two intent classifiers are running locally. The results below measure routing on 200 validation questions. They do not establish answer quality or deployment readiness. See the separate final results for the held-out evaluation.

| Validation baseline | Correct intents | Macro F1 |
|---|---:|---:|
| [TF-IDF + logistic regression](results/validation/tfidf_intent_metrics.json) | 195 / 200 | 97.60% |
| [Multilingual MiniLM + logistic regression](results/validation/embedding_intent_metrics.json) | 197 / 200 | 98.48% |

## Where to start

- **Understand the project** — [Experiment plan](docs/experiment_plan.md)
- **Check how the split works** — [Methodology](docs/methodology.md) and [dataset audit](results/dataset/dataset_audit.json)
- **Inspect mistakes** — [Validation metrics and confusion counts](results/validation)
- **Run the code** — Use either command below from the repository root on macOS or Linux with curl and [uv](https://docs.astral.sh/uv/) installed. No keys or GPU needed.

~~~sh
./reproduce.sh quick   # Download Bitext, create splits, train TF-IDF and run tests
./reproduce.sh full    # Also download the encoder, embed questions and fit the second classifier
~~~

## Repository map

| Directory | What belongs here |
|---|---|
| [docs/](docs) | Experiment design and methodology |
| [src/insurance_eval/](src/insurance_eval) | Python implementation, organized by task |
| [scripts/](scripts) | Environment setup and Git checkpoint helper |
| [tests/](tests) | Reproducibility and leakage checks |
| [results/dataset/](results/dataset) | Dataset profile and frozen row IDs |
| [results/validation/](results/validation) | One metrics file per classifier |
| data/ | Local-only raw downloads, models, processed arrays and predictions |

Read the pipeline in execution order. [Download inputs](src/insurance_eval/download_inputs.py) → [create dataset splits](src/insurance_eval/create_dataset_splits.py) → [encode questions](src/insurance_eval/encode_questions.py) (full only) → [train intent classifiers](src/insurance_eval/train_intent_classifiers.py) → [verify results](tests/test_reproducibility.py).

Use lowercase names with underscores. Python modules describe an action. Result files start with the model name and end with the measurement, such as `tfidf_intent_metrics.json`.

## Save a checkpoint

Stage reviewed files explicitly, then run `./scripts/save_checkpoint.sh "Describe the change"`. This commits, pushes and verifies the remote main branch. A failed push leaves the local commit intact for retry. Synchronization happens at checkpoints. No background process watches your files.

## Explore the 200 validation cases

After running `./reproduce.sh full`, run `.venv312/bin/python reports/build_validation_report.py` and open `data/reports/insurance-validation.html` in a browser. The offline report pairs both prediction files by row ID, checks the saved metrics and includes a threshold simulator and searchable case review. Open the file locally because it contains original Bitext questions and responses. The commentary and regression checks are specific to this validation snapshot.

[Phase A small-model screen and Colab instructions](docs/phase_a.md) · [Aggregate results](results/development/phase_a.json)

[Phase A blind review and scoring](docs/phase_a_review.md)

[Phase B training and paired validation](docs/phase_b.md) · [Validation results](results/validation/phase_b.json)

[Matched system comparison and development probes](docs/validation_comparison.md)

[Phase C routing experiments and limitations](docs/phase_c.md)

[Blinded two-judge audit and hybrid score sensitivity](docs/judge_audit.md)

[Serving measurements and deployment cost scenarios](docs/serving.md)

[Independent blind escalation check](docs/escalation_eval.md) · [Labeling spec](docs/escalation_spec.md) · [Aggregate results](results/escalation/escalation_v1.json)

[Semantic router redesign (dev)](docs/semantic_router.md) · [Blind confirmation v2 (295 cases)](docs/escalation_confirm_v2.md) · [Aggregate results](results/escalation/escalation_v2.json)

[Sealed 780-case final test protocol & two-judge rubric](docs/final_test_protocol.md) · [Immutable manifest](results/final_test/manifest.json) · [Sealed 780-case final results](docs/final_test_results.md) · [Summary JSON](results/final_test/summary.json)
