# Direct Gemini benchmark and cost accounting

The Google API receives the same 39 workflows as the independent OpenAI runs and the same 100 shuffled development IDs. No retriever, correct labels or reference answers enter the candidate prompt. No Google search, external tools or explicit context storage are enabled. A separate classification task supports the short taxonomy. Its numbers must stay separate from intent matches inside generated answers.

## Billing

The [published Google standard rates](https://ai.google.dev/gemini-api/docs/pricing) below were checked on 15 December 2026. Prices are USD per million text tokens. The Gemini 3.8 Flash rates are promotional through 31 December. Update the rate snapshot before running after that date.

| Model | Ordinary input | Cached input | Output including thinking |
|---|---:|---:|---:|
| Gemini 4 Neon | 3.00 | 0.15 | 15.00 |
| Gemini 4 Hydrogen | 1.50 | 0.075 | 7.50 |
| Gemini 3.8 Flash | 0.75 | 0.075 | 3.75 |
| Gemini 3.5 Flash-Lite | 0.30 | 0.03 | 2.50 |
| Gemini 3.1 Flash-Lite | 0.25 | 0.025 | 1.50 |
| Gemini 2.5 Flash-Lite | 0.10 | 0.01 | 0.40 |

Subtract cached tokens from prompt tokens before applying the ordinary rate. Output counts include hidden thinking even when no final answer is returned. For a conservative estimate use the larger of visible plus thinking tokens and total minus input. Actual account charges depend on the active project, billing tier, discounts, quotas, taxes and currency. Verify the invoice in Google AI Studio. Free-tier quota messages were returned on this project, so the list-price estimates do not establish a debit.

The separate local SQLite ledger reserves an upper estimate before each call using request bytes plus overhead and the requested output limit. A $2 guard with $0.05 headroom covers all Gemini experiments in this working copy. Confirmed responses replace reservations with estimated usage. Explicit HTTP rejections release the reservation. Unknown network outcomes remain reserved. Do not delete the ledger between retries. This is a local guard, not a provider-enforced spend limit.

## Run from the repository root

Prepare the CSV and splits with the quick pipeline. Set GEMINI_API_KEY locally or use the existing Desktop file. Keep credentials outside Git. Offline reporting does not load a key.

~~~sh
./reproduce.sh quick
. ./scripts/configure_environment.sh
py="$UV_PROJECT_ENVIRONMENT/bin/python"
"$py" -m insurance_eval.gemini_report
~~~

For an explicitly billable call, run the two-case pilot first. To continue, the paced runner reuses identical responses, skips uncertain reservations, pauses on per-minute limits and stops after repeated temporary service failures or a daily quota message.

~~~sh
"$py" -m insurance_eval.gemini_benchmark gemini-3.5-flash-lite --n 2 --live
"$py" -m insurance_eval.resume_gemini gemini-3.5-flash-lite --live
"$py" -m insurance_eval.gemini_report
~~~

Use --task intent for a separate forced-label run. Full answer generation uses low thinking on Neon, Hydrogen and 3.8 Flash, minimal on 3.x Lite, and no thinking budget on 2.5 Lite. The public summary omits individual replies. Missing responses are neither wins nor errors. Compare only matched IDs. A response with an exact intent label can still give the wrong procedure. No cross-provider quality ranking should be inferred from this report.

### Timeouts

The denominator for each result is the number of responses actually received. A timeout contributes no example, elapsed time or estimated cost. A completed but malformed or truncated answer still counts as a model attempt. Timed-out calls appear separately under `ledger.excluded.timed_out`. The separate `budget_hold_only_usd` covers all unresolved requests, including timeouts. It is a limit on further spending, not a bill. Reruns reuse successful responses and skip unresolved calls.

### Complete-cohort reruns

Every model targets the same 100 development IDs. The report explicitly records missing IDs, including for zero-coverage models. Do not treat a partial result as a final 100-question accuracy. The report does not reduce all systems to the smallest common subset.

For a timed-out request, confirm the previous run has stopped, then use the optional retry setting below. Earlier uncertain charges remain reserved in the same ledger and the retry gets its own reservation. The default skips these requests. A successful response is never overwritten.

~~~sh
GEMINI_RETRY_TIMEOUTS=1 "$py" -m insurance_eval.resume_gemini gemini-3.5-flash-lite --live
"$py" -m insurance_eval.gemini_report
~~~
