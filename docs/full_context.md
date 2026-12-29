# Independent hosted baselines

The first pilot constrained both hosted models to three MiniLM-selected templates. Keep that configuration as a retrieval experiment. The new primary comparison uses the same public development questions, the same two OpenAI models, and **no MiniLM inputs**.

## Three distinct questions

1. Can the model identify the intent? Give it a constant list of 39 labels with short disambiguation guidance. Require one label even if uncertain. Compute exact accuracy and macro F1 without a judge.
2. Can it produce a useful reply? Supply the complete [workflow catalog](../prompts/insurance_workflows.txt) in the system message. Only the question appears in the user JSON. Grade answers against the withheld Bitext response using the unchanged Qwen rubric. The joint task permits clarification. Its exact intent hits are secondary and distinct from forced classification.
3. How does this compare with the original application? Join both runs by row ID. Report changes in judge verdicts, actual provider cost and prompt length. The catalog uses concise product-neutral procedures distilled by hand from training examples. The prior approach used verbatim retrieved templates. Both content and retrieval changed, so the comparison cannot isolate context length alone.

The catalog is an experimental abstraction of Bitext. It is not an insurer-approved manual. A validation check verifies keys and placeholder vocabulary against training rows. It does not validate each instruction. Earlier development failures informed the product guidance. Confirm conclusions on sealed data. With 100 rows, one changed verdict moves the pass rate one point. The exact paired test compares discordant pass/fail outcomes under equal win odds. No human approval is implied.

## Reproduce

From the repository root, prepare Bitext and the frozen splits using the quick path. No embedding download or retriever is necessary for candidate calls. The following commands default to offline replay and will stop without a matching cache.

~~~sh
./reproduce.sh quick
. ./scripts/configure_environment.sh
py="$UV_PROJECT_ENVIRONMENT/bin/python"
"$py" -m insurance_eval.full_context --n 100
"$py" -m insurance_eval.classify_context --n 100
~~~

For billed execution add --live explicitly to each model command. See [pilot controls](development_pilot.md). A cached response preserves the original request time and price. If IPv6 connectivity stalls, set PILOT_IPV4=1 to bind the HTTP client to IPv4. Latencies include connection and queue delays. Traffic and prompt caching may differ between runs.

After reproducing the [original pilot](development_pilot.md), generate the comparison and optional revised review.

~~~sh
"$py" -m insurance_eval.compare_context
"$py" -m insurance_eval.review_answers --full-context
~~~

The revised review uses the same two local methods and replaces both restricted hosted methods. Use the matching --full-context flag to import the new review. Old reviews remain available separately.

## Recovering a partial run

With the previous top-three files and local SQLite cache, run `.venv312/bin/python -m insurance_eval.cached_comparison` after sourcing the environment script. This command has no live mode. It reconstructs each pair from the exact request body, skips rows lacking a candidate or judge response and matches to the prior row by CSV ID. It writes the covered IDs alongside each denominator. Missing rows are never imputed as failures or successes. The membership can differ across models. Avoid cross-model ranking on unequal subsets. Report forced-label classification separately, since it consumes a different set of calls. Only report macro F1 after all 100 classification rows have completed.

The results include API price and timing for the matched candidate outputs only. They exclude judge calls, unmatched outputs and prior reservations. Some first requests experienced network stalls. Use a controlled load test for production latency. Placeholder mismatch counts are literal comparisons against one reference, not semantic grades.

## Completed rerun, 16 December 2026

The replacement key completed the missing GPT-5.4 requests. The 29 new joint responses and 46 intent-only responses returned zero in the platform cost field. The key dashboard tracks BYOK usage separately, so these responses are not free. Do not use the platform-only totals to compare deployment economics. The local spending guard now reserves undiscounted token prices for zero-platform-cost responses. Prior uncertain reservations are not reported as spend. All four 100-row files replayed from cache. The main response score is one automated judge's pass count. In particular, 64 of 100 GPT-5.4 responses contained extra placeholders compared with the reference, and 28 omitted at least one. Those signals can overlap and need manual assessment.
