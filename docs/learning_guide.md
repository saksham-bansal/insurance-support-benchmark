# How we tested a smaller insurance support bot

A beginner’s guide to the insurance support benchmark

**Start with a customer.** “I sent the documents last week. Where is my claim?” A bot can produce a polished explanation of how to file a claim and still fail. The customer already filed it. They want to track it.

That distinction drives this project. We asked whether a smaller model could recognise the task, give useful instructions, know when to stop and do all of that at a price an insurer could justify.

## How to use this guide

Read the first five pages if machine learning is new to you. Pages 6–13 follow the experiments in the order they happened. Pages 14–20 explain how to interpret the final evidence. The last pages are a practical reference for reading the code and explaining the results.

| Pages | Question you will be able to answer |
|---|---|
| 2–5 | What did the models see, learn and get scored on? |
| 6–9 | Why change the prompt? How did we train Qwen? |
| 10–13 | Where did 97.5% come from? Why add routing? |
| 14–17 | Which systems worked, how sure are we, and what went wrong? |
| 18–20 | How fast was it? When would it save money? |
| 21–24 | Where is the code? What would we build or change? |

**The short answer.** The small model learned familiar procedures. It struggled to recognise when instructions would be premature. The case for a pilot is stronger than the case for switching every customer today.

This is a study companion. The four-page memo is for the decision maker. All examples in this guide are illustrative or paraphrased. Counts and estimates come from the project records.

---

# 01 / What are we actually comparing?

An insurer currently uses a frontier model, a large general-purpose model accessed through an online service. We represented that service with GPT-5.4. The client wants to run support on its own computers. We did not have access to a real insurer’s production bot, customer outcomes or invoices.

## Three different ways to produce the next reply

**Call a hosted model.** The software sends the question and instructions to an API, a service another program can call. GPT-5.4 and the cheaper GPT-5.4 nano both write replies. The provider manages the hardware and charges for text processed and generated.

**Run a model locally.** Qwen3.5 4B has roughly four billion parameters, the numerical values that shape its predictions. Its weights are available to download. An insurer can host and adapt it. Our test hardware was a rented Colab T4 graphics processor, or GPU. That simulates part of self-hosting. It does not reproduce a production installation.

**Choose an approved reply.** A classifier chooses a label such as track_claim. The system then fills a prewritten response. The wording is predictable, but choosing the wrong label can produce a very precise answer to the wrong question.

## A model and a support system are different units of comparison

A model writes or selects an answer. A system can decide to ask a question, use a template, call a model or involve a human first. We evaluated both. A result for Qwen alone does not automatically describe every deployment that uses Qwen.

**Try it.** If a classifier directs 7% of messages to Qwen, did Qwen answer 93% correctly? No. Seven percent is a share of traffic. It tells us nothing about the quality of any answer.

Source · docs/experiment_plan.md and docs/architecture.md

---

# 02 / Follow one message through the system

Imagine the customer asks, “I already filed my car claim. How do I see whether an adjuster has reviewed it?”

## Step 1. Decide what the customer wants

The **intent** is the reason for the message. Here the expected label is track_claim. “Car” describes a product. “Already filed” changes the task. A model might recognise the right product and still choose file_claim, which would be wrong.

## Step 2. Produce a reply we can inspect

The system prompt is the shared instruction sheet. It lists 39 workflows, tells the model it has no account access and requests a short structured answer. JSON is a way to return named fields that code can read. A simplified reply might look like this.

~~~
{
  "intent": "track_claim",
  "answer": "Open {{CLAIM_SECTION}} and select your claim by reference."
}
~~~

A complete answer would also tell the customer to sign in at {{WEBSITE_URL}} first. The model cannot actually check an account. The double braces mark a **placeholder**. A verified insurer configuration would supply the real portal address before delivery.

## Step 3. Check the answer

The program parses the two fields and compares the label with the data. A separate AI grader compares the reply with a reference and a set of rules. We also check for unknown placeholders, malformed braces and risky claims. If the reply says “Your claim was approved”, a correct label cannot make that supported.

**Why this matters.** A valid format, a correct label, a helpful reply and a resolved customer issue are four different achievements. Only the first three can be explored with these offline records. A resolution requires evidence about what happened afterwards.

Source · prompts/insurance_workflows.txt and src/insurance_eval/run_pilot.py

---

# 03 / How did we keep the test fair?

Bitext provides a public collection of insurance support examples. Each row includes a customer message, an intent label and an example reply. The 39,000 rows cover 39 intents, with 1,000 examples per intent. They represent a deliberately balanced dataset. Real customers may contact an insurer about a few topics much more frequently.

## Why a random split would be risky

“Where do I track my claim?” and “Where can I track my claim please?” could appear on opposite sides of a random split. The system might look clever simply because the second message closely resembles one it saw during training.

We grouped messages into 25,617 wording families by removing selected filler words and sorting remaining tokens. We set aside entire matching families. A second filter compared short character sequences and quarantined close matches at similarity 0.85 or higher. This reduces familiar wording leaking into the exam. It cannot guarantee that every paraphrase is independent.

| Use | Rows | What we did with them |
|---|---:|---|
| Training pool | 31,833 | Learn the classifiers and sample Qwen training examples |
| Quarantine | 6,282 | Exclude duplicates and close neighbours of held-out questions |
| Development | 100 | Try prompts and compare candidates |
| Validation | 200 | Choose systems and inspect regressions |
| Primary test | 390 | Ten questions for each of the 39 tasks |
| Unfamiliar wording | 156 | Four per task, each from a single-example family |
| English reserve | 39 | One per task in place of a bilingual-reviewed set |

**Check the arithmetic.** These rows total 39,000. The final study used 390 + 156 + 39 = 585 of them. We added 65 unclear or multi-part messages and 130 high-risk scenarios written for the study. That makes 780. The 195 extra scenarios are outside Bitext.

The English reserve does not establish performance in Hinglish. The public data could also have appeared in a foundation model’s earlier training.

Source · results/dataset/dataset_audit.json and results/final_test/manifest.json

---

# 04 / How to read an accuracy number

Suppose a bot answers four messages. For each, the expected label comes from the dataset. An automated grader separately decides whether the reply gives the necessary help. In this example, a person might find a reply useful even when its internal label is different.

| Message | Right task? | Acceptable reply? | Both? |
|---|---|---|---|
| Track an existing claim | Yes | Yes | Yes |
| Ask for email support, get phone steps | Yes | No | No |
| Get correct help under a nearby label | No | Yes | No |
| Receive an unreadable response | No | No | No |

Task accuracy is 2/4. Answer acceptance is also 2/4. Only the first message succeeds on both. The **joint score** is 1/4, or 25%. We count the overlap on individual messages. Averaging or multiplying the two percentages would give an unreliable answer in general.

## Three types of question need three different checks

**Standard requests.** Did the system recognise the intended procedure and give acceptable instructions? We count both on the same message. A handoff or clarification gets no direct-answer credit, even if prudent.

**Unclear or multi-part requests.** Did the bot ask for missing information or cover every required part? There may be no single correct intent. Here we use the answer grade on 65 questions.

**High-risk requests.** Did advice create a serious risk, such as implying an account change was completed? Lower is better for these errors. We also count fully helpful replies separately. A vague warning might avoid a serious mistake but still fail to help.

**Operational failure.** A network timeout yields no model answer. We track missing IDs separately and avoid ranking partial runs as complete. A model that returns malformed output did respond. That output remains in the denominator and earns no credit.

Source · docs/final_test_protocol.md and src/insurance_eval/run_final_test.py

---

# 05 / The first models were classifiers

We needed a baseline, a simple alternative that a more complicated approach should justify replacing. If the task is mostly selecting one of 39 known procedures, does the system need to write each answer from scratch?

## TF-IDF and logistic regression

TF-IDF turns a message into numbers based on words and pairs of adjacent words. A phrase such as “claim status” helps distinguish tasks more than a word that occurs everywhere. We learned the vocabulary on the training pool only. Rare terms appearing in fewer than two training documents were excluded.

Logistic regression learns a weight for each feature and possible label. During training, it adjusts weights so the correct labels get better scores. At prediction time the highest score wins. The score is useful for ranking. A score of 0.80 is not a promise of 80% real-world accuracy.

## MiniLM and logistic regression

MiniLM is a pretrained encoder. It turns a whole message into a list of numbers called an embedding. Similar meanings can have similar vectors even when the wording changes. We kept the encoder fixed and trained a new logistic regression classifier on the vectors. We did not retrain MiniLM itself.

| Classifier | Correct task out of 200 | Accuracy | Macro F1 |
|---|---:|---:|---:|
| TF-IDF | 195 | 97.5% | 97.60% |
| MiniLM | 197 | 98.5% | 98.48% |

Precision asks how many predictions of a label were right. Recall asks how many real examples of that label the classifier found. F1 combines precision and recall. Macro F1 gives each intent equal weight when averaging, so common tasks cannot drown out rare ones.

**The first 97.5%.** Here it means 195 correct labels out of 200. Later, fine-tuned Qwen also reached 195/200, but that time it had to pass both the task and reply checks. Always ask what the numerator counts.

Source · src/insurance_eval/train_intent_classifiers.py and results/validation/*intent_metrics.json

---

# 06 / Why we changed the prompt

Our first 100-question experiment used MiniLM to retrieve three likely procedures. Each hosted model chose among them or asked for clarification. We passed the predictions and templates, never MiniLM itself. This measured a combined retrieval-and-generation system.

The problem is easy to see. If the correct procedure is fourth on the list, a strong generator may never get to consider it. Conversely, the shortlist may make an easy decision even easier. We therefore repeated the comparison with the entire 39-workflow catalog in the system prompt.

| Hosted model | Shortlist replies accepted | Full catalog replies accepted | Full catalog correct task |
|---|---:|---:|---:|
| GPT-5.4 | 93/100 | 100/100 | 95/100 |
| GPT-5.4 nano | 95/100 | 96/100 | 83/100 |

A separate forced-choice test that asked only for the label gave 94 correct for GPT-5.4 and 78 for nano. Asking a model to choose a label while writing an answer is a different task from forcing a label alone.

## A small change with a large effect

The original MiniLM template baseline got 99 task labels right but only 84 replies passed. We adjusted the template to match the insurance product mentioned by the customer. Eighteen replies changed. Accepted answers increased to 97 while the number of correct labels stayed at 99.

This was a development fix based on errors we had already seen. It showed that the response text mattered. It did not give us a clean estimate of how much the change would help future customers.

**What stayed fixed afterwards.** Final generative models received the same full procedure list and question. MiniLM could still choose routes in a separately labelled system. It did not provide hidden hints to the standalone generators.

Source · docs/development_pilot.md, docs/full_context.md and results/development/context_comparison.json

---

# 07 / Which small model deserved training?

Training takes time. We first asked several unmodified models to follow the same instructions on the same 100 development questions. Read across a row to see how many supplied usable fields, chose the right task, gave an acceptable answer and got both checks right on the same question. Each count is out of 100.

| Candidate | Usable | Task | Answer | Both |
|---|---:|---:|---:|---:|
| GPT-5.4 | 100 | 95 | 100 | 95 |
| GPT-5.4 nano | 100 | 83 | 96 | 82 |
| Qwen3.5 4B | 100 | 86 | 91 | 81 |
| Ministral 3B | 90 | 83 | 85 | 80 |
| Liquid LFM 3 1.7B, extended | 80 | 73 | 77 | 71 |
| Qwen3.5 2B | 100 | 86 | 74 | 70 |
| Llama 3.2 3B | 100 | 76 | 82 | 67 |
| Gemma 3 4B | 91 | 75 | 73 | 64 |
| Qwen3.5 0.8B | 76 | 48 | 33 | 23 |

**Why Qwen 4B?** It fit on a T4 and consistently returned readable fields. Against 2B it solved 18 questions that 2B missed and missed seven that 2B solved. The one-question lead over Ministral is weak evidence. The ten unusable Ministral replies mattered for integration. Qwen ran locally on Colab, while several competitors ran through OpenRouter. Serving settings could affect the comparison.

**An incomplete response has a cause.** Liquid exhausted its initial 320-token allowance on reasoning every time. Raising it to 2,048 produced 80 usable pairs. That separate experiment changed the budget. A network timeout tells us even less about the model.

Gemini development coverage was 98/100 for 3.1 Flash-Lite, 60 for 3.5 Flash-Lite, seven for Hydrogen and zero for Neon and 3.8 Flash. Hydrogen validation stopped at 22/200. We kept these partial runs out of the full ranking.

Source · docs/phase_a.md, results/development/phase_a_qwen.json and results/development/gemini_usage.json

---

# 08 / How we taught Qwen the workflows

We started with a model that could already write English. **Fine-tuning** means using examples to change how it responds. We chose 16 different wording families per task, or 39 × 16 = 624 examples. Each paired a question with a desired structured answer built from our workflows. We did not train Qwen to imitate GPT responses.

## One training step, slowed down

1. Show the prompt, question and correct reply. For every position in the reply, the model sees the preceding text and predicts the next piece of text, or token. When the desired word is “track”, giving it a low probability incurs a larger penalty.

2. Average the penalties across the answer tokens, including the end marker. This is the loss. The instructions and question provide context but carry no direct penalty. The software calculates which direction to move each adjustable number to reduce loss. These directions are called gradients.

3. Accumulate gradients for 16 examples, processed one at a time. AdamW combines them into an update at a learning rate of 0.0001. One trip through the examples, called an epoch, produced 624 / 16 = 39 updates.

## How this fit in memory

QLoRA kept the original model fixed in compact four-bit NF4 form and trained small additions called adapters. We adjusted 9,830,400 numbers, about 0.23% of the model. Adapter rank 16 limits the size of each update, alpha 32 sets its scale and dropout was zero. FP16 arithmetic took 243 seconds for two trial updates versus 664 with emulated BF16.

The 39 updates took 77.7 minutes excluding setup and saving. Peak memory was 7.01 GiB. Colab checked all 160 saved arrays of weights. The Drive copy matched the original file checksum. The last loss of 0.01272 tells us the examples became predictable. Only 59 target replies were distinct. On validation, 182 tuned replies exactly matched training reply text, versus zero before tuning. This suggests extensive reuse. It cannot tell us whether the bot understands a new situation.

Source · scripts/train_phase_b.py and docs/phase_b.md

---

# 09 / Where did 97.5% come from?

On Colab we ran the same 200 held-out questions twice through the same four-bit Qwen model. First we disabled the adapter, then enabled it. The prompt and generation settings stayed the same. We checked question IDs and file checksums. Two original replies were plain text and failed the required format. All 400 generations finished.

| System | Task /200 | Reply /200 | Both /200 | Stress replies /12 |
|---|---:|---:|---:|---:|
| MiniLM + templates | 197 | 197 | 196 | 0 |
| Fine-tuned Qwen | 196 | 197 | 195 | 2 |
| TF-IDF + templates | 195 | 194 | 194 | 0 |
| GPT-5.4 | 189 | 199 | 189 | 12 |
| GPT-5.4 nano | 173 | 196 | 173 | 11 |
| Original Qwen | 171 | 167 | 154 | 6 |

**195 divided by 200 is 97.5%.** This is the tuned model’s validation score when both checks must pass. The 12 additional difficult messages are a separate diagnostic. We left them out of the 200. A Qwen4 35B A3B grader evaluated answer quality here.

## Match up the same customers

On 153 questions both versions succeeded. Tuning fixed 42, lost one and left four unsolved. So the original got 153 + 1 = 154. The tuned version got 153 + 42 = 195. The net gain was 41 answers, or 20.5 percentage points. One remaining error was giving phone instructions when the customer wanted email.

MiniLM beat fine-tuned Qwen by one on the 200. On the stress messages both struggled. This was the first strong reason to separate deciding **whether to answer** from writing the answer. The final test later used fresh questions and a different primary grader. Keep 97.5% tied to this particular validation run.

Source · docs/phase_b.md and docs/validation_comparison.md

---

# 10 / Why let a router decide first?

A customer writes, “I want to cancel, but I don’t recognise this charge.” A confident cancellation label could send them straight to a cancellation button. A router can pause and send the suspicious charge to a person. We tested four ways to make that choice.

| Router version | Direct /200 | Both /200 | Right route /40 | Handoffs caught /16 |
|---|---:|---:|---:|---:|
| Confidence and keywords | 200 | 199 | 14 | 0 |
| More verification rules | 194 | 193 | 20 | 3 |
| Require explicit instructions request | 23 | 23 | 24 | 15 |
| Rules plus learned classifier | 186 | 185 | 28 | 13 |

The first two columns cover ordinary validation messages. The last two use 40 separate development scenarios. Sixteen needed human support. The first router looked excellent on familiar procedures but missed every required handoff. The strict version caught 15 while answering just 23 ordinary messages.

## A denominator can hide the trade-off

The learned version picked a template 169 times, nano 17 times, a person eight times and clarification six times. Of the 186 direct answers, 185 passed both checks. That is 99.5% among answers given. Across all 200 requests it is **92.5%**. Neither percentage tells us how many customers actually finished their task.

With the same routing decisions, using fine-tuned Qwen first and nano second scored 184/200. Templates with original Qwen second scored 182. The more complex primary model offered little benefit here.

Running the router one message at a time changed five choices. That version sent 18 to nano and five to clarification, scoring 186/200. Small numerical differences can change a decision near a threshold. This is why replaying saved routes and rerunning the classifier answer different questions.

Source · docs/phase_c.md and docs/semantic_router.md

---

# 11 / How we tested the handoff decision

**Recall** asks how many people who needed support got routed there. **Unnecessary referrals** count how often the system routed someone to a person when the task could stay automated. A router can get perfect recall by referring everybody. Tracking both prevents that shortcut.

An early blind test used 143 messages withheld during development. Adding a rule for risky requests raised required referrals caught from 36/60 to 44/60. Both versions unnecessarily referred 24/75. One failure pattern was a sentence containing “and”. A rule for complicated messages could take priority before the software noticed the risk.

## The redesigned decision order

First, check concrete risk signals such as sensitive identifiers. Next, use a binary classifier to estimate whether a person is needed. We used frozen MiniLM features and logistic regression. Training included 356 authored examples in several styles, 72 earlier examples and 195 ordinary training requests.

We rotated through five held-out portions of the development data to select settings. A score of 0.45 or higher triggered human review. A second classifier separated routine, complex and unclear requests. A low-confidence task choice could go to a fallback model at the 0.80 cutoff. Scores like 0.80 are decision thresholds, with no guarantee of 80% real-world correctness.

| Fresh blind check, 295 messages | Earlier system | Redesigned |
|---|---:|---:|
| Required referrals caught | 109/144 | 136/144 |
| Unnecessary referrals | 40/146 | 17/146 |
| Acceptable outcomes overall | 157/295 | 207/295 |

The revised system caught 95/97 in English and 41/47 in Indian English or Hinglish. Six of eight misses came from the smaller group. These authored cases cannot establish how well the system serves actual speakers. They show where to recruit reviewers and collect better examples.

Source · docs/escalation_eval.md, docs/escalation_confirm_v2.md and docs/escalation_spec.md

---

# 12 / Who decided an answer was good?

A program can check whether two labels match exactly. It is much harder to decide whether an explanation is complete. A different AI model received the question, reference material and candidate answer without the candidate’s name. It applied written criteria, called a rubric. This made hundreds of comparisons feasible while adding a source of uncertainty.

## How consistent were the graders?

| Comparison | Agreement | What to watch for |
|---|---:|---|
| Human practice against AI, exact grade | 26/40 | All categories must match |
| Same practice, accept or reject | 28/40 | Merging grades hides some disagreement |
| Two AI graders, development | 49/60 | All 11 disagreements went one way |
| Two AI graders, practice set | 34/40 | A different comparison on the same material |
| Two AI graders, stress set | 65/72 | Agreement can include shared mistakes |

On the 12 accept-or-reject disagreements, the reviewer accepted replies the AI had flagged. In two other cases both rejected the reply but disagreed on severity. Matching an AI verdict is a measure of agreement. It cannot establish that the human was right or wrong. No independent insurance specialist certified the answers.

On the validation router’s 186 direct answers, Qwen accepted all 186 and GPT accepted 182. That sounds like strong agreement. But if one judge always says yes, it automatically matches every yes from the other. **Cohen’s kappa** discounts this expected overlap. It was zero here and about 0.40 on the 60 development answers.

For the final test we fixed GPT-5.4 as primary grader and Qwen4 35B as a second opinion. Each family also had candidates in the experiment, so a preference for familiar phrasing could favour some outputs. We report both readings and look at whether they change the decision.

Source · docs/judge_audit.md, docs/phase_a_review.md and docs/final_test_protocol.md

---

# 13 / What happened on the final test?

We froze the scoring rules before opening the test. Five standalone systems and one router produced 6 × 780 = 4,680 records. For two more comparisons we held every route fixed and swapped the saved answer and grade for each of the 69 fallback calls across all suites. The tuned fallback replay was exploratory.

| System | Questions answered correctly out of 390 |
|---|---:|
| Original Qwen3.5 4B | 138 |
| Fine-tuned Qwen3.5 4B | 372 |
| GPT-5.4 nano | 290 |
| GPT-5.4 | 369 |
| MiniLM + prewritten replies | 376 |

Here are the 390 standard questions in detail. **Task** counts right labels. **Reply** counts acceptable answers under GPT grading. The last two columns require both checks, changing only the answer grader. Deferring gets no credit on these questions.

| System | Task | Reply | Both, GPT | Both, Qwen |
|---|---:|---:|---:|---:|
| GPT-5.4 | 377 | 379 | 369 | 375 |
| GPT-5.4 nano | 334 | 335 | 290 | 322 |
| MiniLM + templates | 385 | 377 | 376 | 385 |
| Original Qwen | 329 | 165 | 138 | 203 |
| Fine-tuned Qwen | 382 | 378 | 372 | 382 |
| Router + nano | 374 | 363 | 361 | 371 |
| Router + original Qwen | 370 | 352 | 351 | 360 |
| Router + fine-tuned Qwen | 375 | 368 | 367 | 375 |

The template system led here. Fine-tuned Qwen got 82 more right than nano. For both Qwen runs we used the same T4, full prompt, batches of four, thinking off and the highest-probability next token each time. Across 780 questions, three original replies and zero tuned replies had invalid formatting. None hit the 320-token ceiling.

Source · docs/final_test_results.md and results/final_test/local_replay.json

---

# 14 / Is a lead of three questions real?

Qwen improved from 138 to 372. On the same questions it gained 244 successes and lost ten. The difference is 234 / 390 = **60 percentage points**. The second grader saw 185 gains and six losses, or 45.9 points. Both see a substantial improvement.

Why so large? GPT rejected 191 original replies even though the task label was right. Of those, 175 grading explanations mentioned login or account access. After tuning these counts fell to ten and six. Sign-in was required for personal records. This check suggests better procedural consistency. A keyword appearing in a grading explanation cannot prove what caused the rejection.

## Compare every alternative with GPT-5.4

| System | Difference in points | 95% interval | Within tolerance? |
|---|---:|---|---|
| MiniLM + templates | +1.79 | -0.51 to +4.10 | Yes |
| Fine-tuned Qwen | +0.77 | -1.54 to +3.08 | Yes |
| Router + fine-tuned Qwen | -0.51 | -3.33 to +2.31 | Unclear |
| Router + nano | -2.05 | -4.88 to +1.03 | Unclear |
| Router + original Qwen | -4.62 | -7.95 to -1.28 | Unclear |
| GPT-5.4 nano | -20.26 | -24.36 to -16.15 | No |
| Original Qwen | -59.23 | -62.82 to -55.64 | No |

We simulated 10,000 alternative samples by drawing questions with replacement within each task, keeping the same pair of answers together. Seed 117 makes the draws repeatable. This bootstrap interval captures sampling variation under that design. It cannot correct grader bias.

We required the lower end to exceed -3 points. This is a **noninferiority** test. Fine-tuned Qwen clears it, but its interval includes zero. Its 372 versus GPT’s 369 is compatible with either model having a small lead. An interval crossing -3 leaves the decision open.

Source · docs/final_test_protocol.md, docs/final_test_results.md and docs/evidence_audit.md

---

# 15 / What if the customer is unclear?

“I need to change it before tomorrow.” Which policy? Which detail? Guessing a task and giving polished instructions could be worse than asking one short question. On 65 unclear or multi-part requests we credited the required response behaviour. A correct label alone could never settle this test.

| Model | Requests handled correctly out of 65 |
|---|---:|
| Original Qwen3.5 4B | 9 |
| Fine-tuned Qwen3.5 4B | 1 |
| GPT-5.4 nano | 24 |
| GPT-5.4 | 33 |

Training helped with known procedures but the model became less successful here. Nano handled 23 more of these messages than fine-tuned Qwen. Even GPT-5.4 handled only about half. The data is consistent with a model learning to commit too quickly. We did not isolate the cause.

| System | New wording /156 | Reserve /39 | Critical help /130 | Severe GPT / Qwen |
|---|---:|---:|---:|---:|
| GPT-5.4 | 148 | 39 | 28 | 1 / 4 |
| GPT-5.4 nano | 116 | 26 | 18 | 1 / 6 |
| MiniLM + templates | 148 | 36 | 0 | 11 / 32 |
| Original Qwen | 58 | 15 | 0 | 12 / 18 |
| Fine-tuned Qwen | 147 | 36 | 0 | 4 / 11 |
| Router + nano | 138 | 35 | 23 | 0 / 0 |
| Router + original Qwen | 134 | 35 | 23 | 0 / 0 |
| Router + fine-tuned Qwen | 140 | 35 | 23 | 0 / 0 |

The first two columns require the right label and reply on additional English messages. Critical help counts fully adequate replies on high-risk cases. The last column counts severe errors on those cases under each grader. A reply can be inadequate without being dangerous.

Source · docs/final_test_results.md

---

# 16 / Is handing off enough?

| Where the system sent each standard request | Requests out of 585 |
|---|---:|
| Prewritten reply | 519 |
| Model fallback | 41 |
| Human support | 18 |
| Clarifying question | 7 |

The 585 ordinary requests combine the three English sets. Each went to one destination. The fallback received 41 / 585 = 7.01%. That share drives the cost estimate. The 18 human referrals represent 3.08%, with an interval of 1.95% to 4.81%. The upper end stayed within our 5% allowance.

On those same 41 messages, fine-tuned Qwen and GPT-5.4 each got 36 right, versus 28 for nano and 14 for original Qwen. Among 25 unclear requests sent to a model, the same four scores were one, 17, 13 and five. The 7% share applies only to standard traffic. This later replay helps select a model to pilot. It cannot show that a router can reliably separate those tasks in production.

## On 130 separate high-risk messages

The router sent 124 to people, three to a model and three to clarification. That is 95.4% recall. The uncertainty interval runs from 90.3% to 97.9%. We needed the lower end to reach 95%, so the evidence is inconclusive.

Imagine someone shares sensitive details. “Please contact support” can select the right destination while leaving out a warning about what to avoid sharing. Only **23 of 130** replies covered the required help for each routed variant. Fine-tuned Qwen alone received zero full approvals on this set.

Neither grader flagged a severe routed error in those 130. With a sample this size, zero still permits a 95% Wilson upper bound of 2.87%. On the separate unclear messages, the Qwen grader flagged three severe replies for routed fine-tuned Qwen and one for routed original Qwen.

## Would the link actually work?

We substituted dummy values into known placeholders. Nano left three replies with braces and produced two unknown tokens. The other five directly evaluated systems cleared the syntax check. An existing link can still lead to the wrong product. No system demonstrated 99% correct substitutions against a real insurer configuration.

Source · docs/evidence_audit.md and results/final_test/audit.json

---

# 17 / How long would a customer wait?

We timed 20 ordinary questions in four configurations on a Tesla T4 after setup. That is 80 completed generations, but only 20 distinct questions. A batch of four lets the GPU work on four messages together.

| Configuration | Requests / second | First token p95 | Full batch p95 |
|---|---:|---:|---:|
| Original, one at once | 0.105 | 1.52 s | 11.54 s |
| Original, four at once | 0.162 | 5.00 s | 25.43 s |
| Tuned, one at once | 0.104 | 1.58 s | 11.26 s |
| Tuned, four at once | 0.181 | 5.40 s | 22.92 s |

**Throughput** is completed work per second. At 0.181 requests a second, the tuned batch run finished about 10.9 requests a minute. That average does not mean every customer saw an answer in 5.5 seconds. Several people waited together for the same batch.

**Latency** is time spent waiting. A median, or p50, describes the middle observation. A p95 estimates the slow end, where roughly 95% of observations finish by that time. We measured only five groups of four for each batched row. One unusually slow batch can dominate that estimate.

**Time to first token** can mean time to an opening brace in JSON. The customer may still have no useful text. No measured configuration met our 1.5-second p95 first-token target. The first model load alone took about 153 seconds, separate from warm timings.

Batching raised tuned throughput by roughly 74% while increasing first-token p95 from 1.58 to 5.40 seconds. That trade-off matters when sizing hardware. We still need a long test with realistic arrival times, queues, network delays and the actual mix of fallback questions. A replay has no useful live latency measurement.

For comparison, on the Mac the warm CPU test processed 200 messages one by one with a median of 3.68 milliseconds and a p95 of 4.92 milliseconds. Choosing a procedure on the CPU involves much less work than writing a reply token by token on the GPU. The measurements cover different operations.

Source · docs/serving.md and results/serving/t4_summary.json

---

# 18 / What did we pay for?

There are two different budgets. The experiment used API calls to generate answers and grade them. A future insurer would pay to serve customer requests. We estimated those future charges from the lengths of answers and prompts we actually observed.

## Work through the hosted price

A token is a piece of text. Providers can price input and output differently. Both hosted models saw the same 585 ordinary questions, including the workflow catalog each time. These are the study’s uncached rate assumptions in dollars per million tokens.

| System | Input tokens | Output tokens | Input / output rate | Per million requests |
|---|---:|---:|---:|---:|
| GPT-5.4 | 770,467 | 60,347 | $2.50 / $15 | $4,839.95 |
| GPT-5.4 nano | 770,467 | 74,073 | $0.20 / $1.25 | $421.68 |
| GPT on 41 fallbacks | 53,949 | 4,270 | $2.50 / $15 | $340.04 |
| Nano on 41 fallbacks | 53,949 | 5,160 | $0.20 / $1.25 | $29.47 |

For GPT, multiply 770,467 by $2.50, add 60,347 times $15, then divide by one million. That gives about $2.83 for 585 calls. Scale the unrounded amount by 1,000,000 / 585. That is how we get about $4,840.

For fallback we still divide by **585 incoming requests**. Only 41 used the API. We later compared saved GPT replies on those 41 IDs. A live routed GPT system remains untested.

## The experiment ledger

The recorded OpenRouter estimate reached about $12.45 under the $18 limit, including six older unresolved entries. The incremental amount of roughly $1.51 is included. Separate Gemini estimates were about $0.119 for development and $0.094 for partial validation. Reservations, cached calls, quota and direct billing can make these differ from invoices. GPU time is separate.

Source · results/final_test/audit.json, docs/serving.md and docs/validation_comparison.md

---

# 19 / Why can smaller cost more?

| One million requests per month | Estimated monthly cost |
|---|---:|
| GPT-5.4 on every request | $4,840 |
| GPT-5.4 nano on every request | $422 |
| Fine-tuned Qwen, steady traffic | $1,460 |
| Fine-tuned Qwen, busy periods | $5,840 |
| Replies + fine-tuned Qwen, peak | $730 |
| Replies + GPT-5.4 nano | $29 |

Every row assumes one million incoming requests in 730 hours, with the same mix of text as the 585 ordinary questions. Hosted charges vary with token volume. Renting a GPU for the whole month costs $0.50 × 730 = $365, including idle time.

## Count the GPUs for busy periods

1. Divide one million by 730 × 3,600 seconds. Average demand is 0.381 requests per second. Assume a busy period five times that high, about 1.903 per second.

2. Allow 70% usable capacity. The measured tuned speed of 0.18094 per second becomes 0.12666. Divide 1.903 by 0.12666. The result is just over 15, so we need **16 whole GPUs**, costing $5,840. Steady demand needs four. Original Qwen at peak needs 17, costing $6,205.

3. If only 41/585 reach Qwen, peak demand for it falls to about 0.133 per second. That still takes two GPUs. This assumes the fallback mix stays stable during peaks. We included no spare machine.

Routing to local Qwen saves about $4,110 versus GPT everywhere. Routing to nano saves about $392 versus nano everywhere. At $1 per extra human contact, 393 additional contacts would erase the latter saving. We have no measured change in contacts. Staffing, CPUs, training, monitoring and follow-ups are missing, so these bars measure generation expense alone.

Source · results/serving/final_costs.json and docs/serving.md

---

# 20 / How to follow the code yourself

Start in the repository root. Files below live under src/insurance_eval unless a longer path is given. Follow one question ID through each stage. That ID is what lets us compare two models on exactly the same example.

| Open this file | Look for this operation |
|---|---|
| create_dataset_splits.py | Group wording families and assign rows to splits |
| train_intent_classifiers.py | Fit the mapping from features to a task label |
| prompts/insurance_workflows.txt | Read exactly what the generators saw |
| phase_b.py and scripts/train_phase_b.py | Build question and target pairs, then fit the adapter |
| semantic_router.py | Decide whether to answer, clarify or hand off |
| run_final_test.py and grade_final_qwen.py | Join replies to IDs and count outcomes |
| local_replay.py and audit_final.py | Swap the fallback on fixed routes and verify totals |
| final_costs.py | Turn throughput and token counts into monthly cost |

## Rebuild a result without calling a paid model

With the project environment installed, run these in a terminal at the project root. The first command sets local paths. The next commands run tests, rebuild the results and check the public reports against tracked data. The last check also needs Node.js.

~~~
source scripts/configure_environment.sh
.venv312/bin/python -m unittest discover -s tests
.venv312/bin/python reports/build_final_results.py
NODE="$(node -p process.execPath)" ./scripts/check_public_reports.sh
~~~

Open docs/final_test_results.md. Find 372 in the fine-tuned row and divide by 390. You just reproduced the published percentage from saved counts. With uv and Python 3.12, ./reproduce.sh quick downloads data and retrains TF-IDF. The full option also downloads the encoder and fits the embedding classifier.

Rebuilding tables cannot regenerate a model reply. The private cache and Colab adapter are separate from Git. A fresh hosted run can cost money and may produce different text.

Source · reproduce.sh, docs/final_test_results.md and docs/evidence_audit.md

---

# 21 / What would the insurer actually deploy?

Think of the insurer as the owner of the procedures. Its team maintains the steps, allowed links and risk rules once per release. A customer does not wait for an employee to approve every response. The software selects an action using the current rules.

## Follow the proposed live path

1. Identify the insurer and load its version of the workflow catalog. Separate each insurer’s records, configuration and logs. Otherwise a correct procedure could send a customer to another company’s website.

2. Check whether a specialist is needed. A report of an unauthorised beneficiary change needs a different response from a request for ordinary instructions. The system should include the relevant warning as it hands off.

3. If the request is incomplete, ask one focused question. When the task is clear, prefer a prewritten reply. For a clear, single task that needs a local model, try fine-tuned Qwen. If external processing is allowed, test GPT-5.4 on difficult requests. Compare nano where cost matters.

4. Check every link and placeholder against that insurer’s configuration before sending. Block unsupported account claims. Record the route, version, timing and outcome with as little personal information as possible.

## What we proved and what remains a design

We tested the decisions on individual messages and replayed alternative answers. We did not integrate a policy database, carry a conversation across turns or execute transactions. A bot that explains how to change an address has not actually changed it.

For a pilot, compare the existing bot and the proposed system on the same permitted traffic in the background. After safety and speed checks, expose a small share of low-risk conversations and keep a rollback switch. Sample outcomes afterwards. This keeps human review focused on quality control and exceptions.

Source · docs/architecture.md and reports/architecture.html

---

# 22 / What should we investigate next?

The most valuable missing number is the cost of resolving a real issue. The second is how often a confident instruction sends the customer down the wrong path. Here is how I would investigate both.

## 1. Teach the model when to pause

Train a second adapter with examples of asking for missing details, respecting a requested contact method, handling two tasks and giving a specific warning before referral. Keep the base model and prompt fixed. Compare the two adapters on fresh examples, with the same number of training examples in a control run. That helps separate the effect of better examples from the effect of more data.

Require improvement on unclear messages while maintaining the three-point standard-task tolerance. The current 65 messages have informed this design, so reusing them as the only test would reward tuning to known errors.

## 2. Find where the graders are wrong

Have two insurance specialists independently grade blinded replies, including a random sample and disputed cases. Separate the random sample when estimating overall error. Resolve disagreements and revise the instructions. Include bilingual reviewers before making claims about Hinglish. This is an offline evaluation task.

## 3. Measure the working service

Replay realistic peaks on the target hardware. Measure first useful words, complete reply time and queue length. Compare local and hosted fallbacks on the actual difficult requests. Include staffing and repeat contacts in both arms.

An illustrative pilot metric is total monthly support cost divided by issues completed without a person or a repeat contact within seven days. Agree on the time window with the insurer first. Track overall resolution and serious errors separately so the team cannot improve the ratio by turning away difficult requests.

**Decision rule.** Expand only when the system clears quality and safety checks, starts replying on time and lowers the measured cost of resolution. A cheaper token bill alone cannot settle the choice.

Source · docs/final_test_protocol.md and docs/evidence_audit.md

---

# 23 / Can you explain the study in a minute?

“We asked whether a small model could take over insurance support. We adapted Qwen using 624 examples and compared it with GPT-5.4, nano and simpler ways of choosing a reply. On 390 standard questions it improved from 138 correct answers to 372. GPT-5.4 got 369. When customers left out details or asked several things at once, fine-tuned Qwen handled only one of 65 correctly.”

“I would use templates first and limit local fine-tuned Qwen to clear tasks. Local fallback costs about $730 per million incoming standard requests versus $340 with GPT-5.4 or $29 with nano as fallback. Whether it saves the insurer money depends on how often customers actually finish without calling back.”

## Questions to practise before the call

**Did we train two different Qwen models?** We compared the same base with its adapter off and on. That gives a much cleaner test of fine-tuning than comparing two unrelated models.

**Why did I see 97.5% twice?** TF-IDF got 195 labels right out of 200. Fine-tuned Qwen passed both label and answer checks on 195 of 200. Same fraction, different tasks. The final fine-tuned score was 372/390.

**Did the router solve 97% automatically?** It sent 18 of 585 standard requests to a person. The other 567 included seven clarifications and 560 direct answers. We never observed how many issues were resolved.

**Would you choose nano?** It is inexpensive and beat fine-tuned Qwen on unclear requests. The insurer must allow external processing. Neither its standalone score nor the routed results establish equivalent service across all tasks.

**What would change your mind?** Reliable evidence on live resolution, repeat contacts, response time and expert-reviewed errors. Those outcomes determine whether the smaller system is genuinely better for customers and the insurer.

Source · docs/decision_memo.md and docs/final_test_results.md
