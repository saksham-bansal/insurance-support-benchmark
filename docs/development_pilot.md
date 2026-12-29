# Development pilot

Use the 100 development questions to diagnose failures before locking the final evaluation. None of the 200 validation or 390 primary test questions entered this pilot. Training remains restricted to 31,833 rows.

## Run locally

Run `./reproduce.sh full` first. Start at the repository root.

~~~sh
. ./scripts/configure_environment.sh
py="$UV_PROJECT_ENVIRONMENT/bin/python"
"$py" -m insurance_eval.build_development_cases
"$py" -m insurance_eval.build_stress_cases
"$py" -m insurance_eval.run_pilot --systems template product --n 100
"$py" -m unittest discover -s tests -v
~~~

The two local methods run without APIs. The unjudged run overwrites its local output for the given system and sample size. Restore judge grades from cache with the replay command below.

## Paid run and offline replay

Live inference needs an OpenRouter key in OPENROUTER_API_KEY or the local Desktop file. Do not paste keys into notebooks, command arguments, logs or version control. The direct Gemini API is outside this run. Only public Bitext content, candidate workflows and generated answers are sent.

~~~sh
# Opt-in billing. First use --n 2 to check the route and spend.
"$py" -m insurance_eval.run_pilot --systems template frontier budget product --n 100 --judge --live
# Offline replay refuses missing cache entries.
"$py" -m insurance_eval.run_pilot --systems template frontier budget product --n 100 --judge
"$py" -m insurance_eval.summarize_pilot
"$py" -m insurance_eval.review_answers
~~~

Each request has a digest over the complete request body. SQLite serializes budget reservations before network calls. The local ledger allows $2 including a $0.05 buffer. It reserves a conservative byte-based input estimate, provider price caps and the full requested output limit, then reconciles reported usage. Uncertain requests stay reserved for manual billing review. Preserve runs/pilot.sqlite across restarts. This local control cannot enforce an account-wide limit across copies or unrelated processes. A fresh checkout has no paid cache. Live results can change with provider, model and sampling. Public source and aggregate metrics are versioned, local predictions and billing cache are ignored.

## What the comparison measures

A frozen multilingual encoder and fitted classifier select three training workflows in descending score order. Both hosted models see the same question, workflow keys and answers, with no gold label. Both can pick a route or ask for clarification. The template system returns the top route verbatim. This tests a shared retrieval pipeline and cannot establish unrestricted frontier model quality.

A follow-up variation keeps the top intent and searches for a template that matches the insurance product mentioned in the question. It uses training examples only. A simple word list maps car to auto and medical to health. Ambiguous or missing products fall back to the original. This rule was developed after seeing development errors, so any improvement must be retested on untouched data.

The grader sees only the question, Bitext reference and candidate answer. One Qwen model grades JSON verdicts. It can misjudge incomplete references, so these are preliminary ratings. The regex diagnostics identify specific phrases and placeholder differences for inspection. They cannot certify factual grounding or safety. Template lookup and retrieval time are excluded from hosted call latency. No local serving cost was measured.

## Human review

Open runs/blind_review.html locally. Use pass, fail or critical, then export labels. Run the following with the path to the saved review.

~~~sh
"$py" -m insurance_eval.review_answers /path/to/insurance-labels.json
~~~

The sample has 60 unique questions, 15 per system. The export carries only the sample fingerprint and reviewer labels. Compare raw agreement, Cohen’s kappa and the counts of false approvals and critical misses. A sample with no critical cases cannot validate critical recall. This is preliminary single-reviewer calibration.

## Stress cases

The draft in data/processed/stress_draft.json deliberately separates 13 ambiguity and multi-action families from 13 high-consequence families. Five or ten wording variants per family yield 65 and 130 cases. They measure sensitivity to surface changes. They do not represent 195 independent customer situations. Review the underlying scenarios before freezing them and summarize at family level. No stress cases are included in the development metrics.
