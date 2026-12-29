# Should we use a smaller open-weight model?

An insurer wants to run its support bot on its own hardware. I used GPT-5.4 as the benchmark and tested whether a smaller model could maintain service quality at a lower cost.

**Start with prewritten replies.** Where external processing is allowed, pilot GPT-5.4 for difficult requests and compare nano as the lower-cost option. Where data must stay local, limit fine-tuned Qwen to clear, single-task questions. Ask for missing details before giving instructions.

## What did fine-tuning buy us?

“I filed a claim last week. Where can I see its status?” A useful reply tells the customer how to sign in and track an existing claim. Instructions for filing a new claim send them back to the start.

I fine-tuned Qwen3.5 4B, a downloadable four-billion-parameter model, on 624 examples across 39 insurance procedures. I also tested whether a much simpler system could recognise the task and select an approved reply.

| System | Questions answered correctly out of 390 |
|---|---:|
| Original Qwen3.5 4B | 138 |
| Fine-tuned Qwen3.5 4B | 372 |
| GPT-5.4 nano | 290 |
| GPT-5.4 | 369 |
| MiniLM + prewritten replies | 376 |

Fig. 1 · A correct answer required both the right task and useful instructions. MiniLM selected a prewritten reply. The four generative models wrote their own replies from the same catalog of procedures.

Fine-tuning lifted Qwen from **35.4% to 95.4%**. GPT-5.4 scored **94.6%**. The three-answer lead is too small to call a winner. On another 156 questions with unfamiliar wording, fine-tuned Qwen got 147 right and GPT-5.4 got 148.

**The best score came from selecting a reply.** The business question is where a model adds value once the straightforward requests are already covered.

---

## Which requests need a model?

We tested 780 single messages, keeping related phrasings together when splitting training and test data. The 585 standard questions included 390 in the main comparison, 156 with unfamiliar wording and 39 additional English questions. Each generator saw all 39 procedures without hints about the likely task.

On **65 unclear or multi-part requests**, a good answer had to ask for missing details or address every part. “Can I change it?” calls for a question before instructions.

| Model | Requests handled correctly out of 65 |
|---|---:|
| Original Qwen3.5 4B | 9 |
| Fine-tuned Qwen3.5 4B | 1 |
| GPT-5.4 nano | 24 |
| GPT-5.4 | 33 |

Fig. 2 · Each model answered all 65. Fine-tuning improved procedural answers but hurt performance here.

## Follow the requests that actually reached a model

The router sent 519 of 585 standard requests to prewritten replies, 41 to a model, 18 to a person and seven to clarification. That **7% model share** describes standard traffic. On the separate unclear set, 25 of 65 reached a model.

| Saved answers on identical requests | Standard /41 | Unclear /25 |
|---|---:|---:|
| MiniLM + prewritten replies | 30 | 0 |
| Original Qwen | 14 | 5 |
| Fine-tuned Qwen | 36 | 1 |
| GPT-5.4 nano | 28 | 13 |
| GPT-5.4 | 36 | 17 |

Fig. 3 · This retrospective comparison uses the same selected messages for each system. The standard column requires the right task and answer. The unclear column scores the answer alone.

GPT-5.4 offers the strongest fallback here. Nano cost less but got two fewer standard requests right than templates. Locally, clarify first and separate multi-part requests into confirmed tasks. The proposed split has yet to be tested end to end. With fine-tuned Qwen as the sole fallback, the system scored 367/390. The uncertainty range still allowed a 3.33-point drop versus GPT-5.4, beyond our three-point limit.

**High-risk cases.** The router referred 124 of 130 high-risk cases and both graders flagged zero critical errors for the routed system on this set. Only 23 replies gave all required help. Generic handoffs often missed warnings such as pausing before accepting a disputed settlement. Add warnings by risk category and retest them.

Note · GPT-5.4 graded replies without model names. Qwen4 35B provided a second opinion. Insurance experts have yet to validate the grades.

---

## What does automation cost at different volumes?

Hosted APIs bill for text processed. A dedicated local GPU costs $365 a month even when idle. At 100,000 incoming requests, a single T4 for fallback costs more than eight times as much as sending every request to nano.

| Monthly generation cost | 10K | 100K | 1M | 10M |
|---|---:|---:|---:|---:|
| GPT-5.4 on every request | $48.40 | $484 | $4,840 | $48,400 |
| Nano on every request | $4.22 | $42 | $422 | $4,217 |
| Templates + GPT-5.4 | $3.40 | $34 | $340 | $3,400 |
| Templates + nano | $0.29 | $2.95 | $29 | $295 |
| Templates + fine-tuned Qwen | $365 | $365 | $730 | $4,015 |
| T4 GPUs for local fallback | 1 | 1 | 2 | 11 |
| Fine-tuned Qwen on every request | $365 | $730 | $5,840 | $55,115 |

Fig. 4 · Monthly incoming requests per insurer. All fallback estimates use the same 41/585 standard mix. Prices assume uncached APIs, fivefold peaks, batches of four, 70% usable capacity, 730 hours at $0.50 per T4-hour and no spare GPU. Excludes CPU, training, staffing, operations and site reliability engineering.

## Local hosting carries a residency premium

At one million requests, **$730 for local fallback exceeds both $422 for nano everywhere and $29 for nano fallback**. Even GPT-5.4 as a fallback costs only $340. These options deliver different quality. The case for dedicated T4s rests on where the insurer can process customer data.

At ten million, local fallback narrowly beats nano on every request, by $202 before operations. It still costs over 13 times as much as nano on the same fallback traffic. Volume alone does not close that gap.

## Two costs the token bill misses

**Peak capacity.** Running fine-tuned Qwen on every request at one million per month needs four T4 GPUs with steady demand and 16 at peak. All four configurations missed the 1.5-second target for the first token at the 95th percentile. Benchmark vLLM with prefix caching for the shared instructions and compare TensorRT-LLM under realistic peaks before assuming any speedup.

**Repeat contacts.** At $1 per extra staff contact, 393 extra contacts erase the monthly savings from templates plus nano versus nano alone at one million requests. Compare cost per issue resolved without staff help. The study measured single replies, so that outcome remains open.

---

## How one platform could run this for 20 insurers

Share the release process across insurers. Give each insurer its own runtime, access controls and rollback switch. The same product can then support both local-only and approved hosted deployments.

~~~text
SHARED CONTROL PLANE   /   Shared across 20 insurers
Version workflows   >   Run checks per insurer   >   Sign and deploy approved releases
Signed release down   |   Aggregate metrics up
CUSTOMER DATA PLANE   /   One isolated VPC or on-premises installation per insurer
Request   >   Risk and task checks   >   Choose a response   >   Validate and send
Template   |   Clarify   |   Permitted model   |   Warning and specialist
~~~

Fig. 5 · Proposed design. Transcripts, keys, adapters and evaluation examples stay inside each insurer’s environment. Only an explicit insurer policy can allow a redacted request to reach a hosted provider.

## Who approves what?

**The platform automates** testing each version against insurer-specific examples inside the customer environment, comparing quality, latency and cost, and deploying approved versions to a small traffic share. A failed check blocks promotion. A regression rolls back that insurer alone.

**The insurer signs off** on procedures, risk rules, external data access and release thresholds. Routine replies go out automatically. High-risk cases get a specific warning and a specialist. A local-only deployment asks for clarification on unclear requests and uses fine-tuned Qwen only for clear procedures. An outage never overrides the data policy.

## What breaks first at scale?

**Policy changes.** A stale link or settlement rule can affect thousands of replies. Keep procedures in versioned configuration, test every change and publish it independently of model training.

**Language and handoffs.** An earlier blind test caught 95/97 required referrals in English and 41/47 in Indian English or Hinglish. Track missed and unnecessary referrals by insurer and language. Have bilingual reviewers check disputed cases when rates shift.

**Silent regressions.** Changing batch size shifted five routing decisions in 200 validation cases. Pin runtime and grader versions, replay a fixed sample before upgrades and review disagreements against expert labels.

**Peak demand.** A busy insurer can exhaust capacity before the monthly average looks unusual. Isolate queues, enforce per-insurer quotas and alert on waiting time before adding another GPU.
