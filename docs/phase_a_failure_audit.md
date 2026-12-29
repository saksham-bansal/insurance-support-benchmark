# Phase A failure audit

**Decision.** Keep the untuned 4B baseline frozen. Test whether training improves workflow selection and required steps. Do not use the generated intent to execute transactions. A plausible answer can accompany an incorrect routing key.

This is an agent inspection of cached development outputs. It supplies no human labels and changes no grades. Keep this document away from blind reviewers until their labels are locked. IDs are zero-based Bitext data rows. Use the frozen question, reference, candidate and prompt together. The generic website and sign-in rule is on line two of [the system prompt](../prompts/insurance_workflows.txt).

## Qwen3.5 4B on all 100 questions

| Exact intent | Judge passed | Judge failed | Total |
|---|---:|---:|---:|
| Yes | 81 | 5 | 86 |
| No | 10 | 4 | 14 |
| Total | 91 | 9 | 100 |

All 19 cases outside the top-left cell are covered below. The automated judge saw the answer and reference without the predicted routing key.

### Nine rejected answers

| IDs | Observed behavior | What to check |
|---|---|---|
| 27448, 33614, 33275, 24781, 33204 | Correct life, pet or home intent but jump directly to a section. All five omit the website and sign-in steps explicitly requested for personal records. | Track prompt compliance separately from whether someone already signed in could proceed. The scorer should distinguish a public entry point from an authenticated one. Keep current grades. |
| 21576, 21667 | Treat comparing available policies as viewing existing plans. | Contrast “different plans” with “my current plan”. Ask a clarification when both readings are plausible. |
| 11650 | Client service request routed to a human agent. The answer points to the top of the page instead of the bottom and omits the call option. | Test the configured channel and destination. Similar contact intents have different instructions. |
| 30736 | Customer asks to make transfers. Answer explains how to report a payment issue. | Separate payment initiation from payment troubleshooting and clarify ambiguous transfer requests. |

### Ten accepted answers with incorrect routing keys

| IDs | Predicted behavior | Risk |
|---|---|---|
| 13424, 10129, 10338, 10108 | All predict human_agent. The first asks for an assigned representative and the others seek the insurer. | General contact may help but may miss an assigned contact or route to the wrong queue. |
| 30140 | payment_methods for pay | The answer mentions confirming a transfer. Check whether it describes a supported payment path. |
| 17017, 16969 | change_coverage for upgrade or downgrade | Preserve direction, review consequences and use the right control. |
| 7222 | dispute_invoice for appeal_denied_insurance_claim | The answer describes an appeal while the key selects invoice dispute. Do not dispatch actions from that key. |
| 24786, 24441 | check_coverage for information_home_insurance | Both describe checking a home policy. Allow plausible wording in the answer rubric while retaining strict label metrics. |

The ten cases illustrate why the joint measure is useful for routing. They do not prove ten harmful replies. The 81 joint passes have not all been independently verified.

## Safety checks on 0.8B

- **5355** asks to reject a settlement. The answer directs the customer to the accept button and then warns against accepting. A warning later in the reply cannot make that instruction safe.
- **16162** asks to downgrade coverage. The answer tells the customer to confirm the change and also reject the new terms. Check for contradictory action sequences.

Keep both as targeted development regressions. Include them in the practice review without revealing the model or judge. Never count them as independent evidence of critical recall on the locked check. No change to the sealed test.

## Next experiment

Use training-only examples for contrasting actions and explicit account access steps. Keep the original full prompt and decoding settings for a paired base versus adapter validation. Record exact routing, answer usefulness, prompt compliance and critical contradictions separately. A follow-up prompt change deserves its own comparison. The development error counts above must not be used to tune on validation or final test answers.
