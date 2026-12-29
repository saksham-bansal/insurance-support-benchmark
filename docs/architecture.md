# How one platform could operate insurance support across tenants

For clear single-task questions that need generation, fine-tuned Qwen is a local candidate. For unclear requests, ask for missing details and confirm each task before giving instructions. Where external calls are allowed, pilot GPT-5.4 on difficult requests and compare nano on cost. This proposed split requires fresh end-to-end validation.

The diagram separates the release process from the path of a customer request. The counts describe the 585 routine benchmark questions. Nano was the original fallback. We also replayed original and tuned Qwen on the same fallback IDs. Neither replay measures production latency. Signed releases, tenant isolation, post-generation controls and live rollback describe the proposed product.

[Open the interactive deployment diagram](../reports/architecture.html) after downloading it. Toggle the residency policy to see the fallback path change.

~~~mermaid
flowchart TB
    subgraph release["Release process per insurer"]
      cfg["Approved workflows and policies"] --> train["Train and test inside tenant"]
      train --> gate{"Quality and safety gates passed?"}
      gate -->|No| hold["Keep current version"]
      gate -->|Yes| sign["Insurer approves signed release"]
    end
    subgraph runtime["Insurer runtime"]
      gw["Request and tenant identity"] --> route["Safety rules, referral risk, workflow confidence"]
      route -->|519| template["Approved template"]
      route -->|41| policy{"Hosted egress allowed?"}
      route -->|18| refer["Warning and human referral"]
      route -->|7| clarify["Clarifying question"]
      policy -->|No| local["Local model or referral"]
      policy -->|Yes| redact["Redact and apply provider policy"]
      template --> check{"Rendering and policy checks pass?"}
      local --> check
      refer --> check
      clarify --> check
      check -->|Yes| send["Deliver and track outcome"]
      check -->|No| stop["Block reply and hand off"]
    end
    sign -.-> route
    redact --> api["Approved hosted provider"]
    api --> check
    send -.-> stats["Aggregate metrics and rollback alerts"]
    stop -.-> stats
    stats -.-> gate
~~~

A tenant with no approved release stays on its existing support channel. Restricted tenants disable external calls even during outages. Keep adapter selection, cache keys, queues and rollback scoped to the insurer and release. Share immutable weights only where contracts permit. A traffic spike at one insurer should hit its quota before it delays another insurer’s requests.

## 2. Core Design Principles

1. **Separate insurer business rules from model weights.**
   Insurers frequently change URLs, helplines, fee policies, and workflow steps. Keeping approved workflow text and placeholder values in a versioned **Insurer Config Store** (rendered deterministically by the template engine or injected at runtime) lets carriers ship policy updates in minutes and rerun deterministic checks without retraining models.
2. **Strict tenant isolation at every layer.**
   - **Shared:** immutable base weights (e.g., `Qwen3.5-4B`, frozen MiniLM ONNX) and evaluation harness code.
   - **Strictly per-tenant (separate encryption keys, storage buckets, VPC namespaces):** raw transcripts, fine-tuned LoRA adapters, semantic router weights, approved templates, sealed holdouts, and runtime logs.
   - **Residency enforcement:** data-dependent jobs (profiling, training, evaluation) run inside the customer VPC or an approved India-hosted runtime. External API fallback (GPT-5.4 or nano) is disabled by a deployment-level policy flag for restricted tenants.
3. **Defense-in-depth routing (`batch=1` pinned).**
   - *Layer 1 — Deterministic `hard_guard`:* catches unambiguous identity-misuse patterns and concrete PII/identifiers (SSNs, account/routing numbers, emails, policy IDs) and passes unmatched requests to the semantic gate.
   - *Layer 2 — Semantic safety gate:* binary `P(human | embedding)` evaluated **before** complexity or workflow confidence, preventing compound-request logic from swallowing required referrals.
   - *Layer 3 — Borderline LLM triage (for strict SLAs or code-mixed traffic):* messages in the uncertainty band (e.g., `0.25 ≤ P(human) ≤ 0.70`) or Romanized Hinglish can route to a lightweight LLM triage call rather than relying solely on frozen MiniLM.
   - *Layer 4 — Post-generation deterministic validator:* blocks unresolved placeholders (`{{...}}`), malformed braces, and high-risk assertion patterns before any reply reaches a customer.
4. **Automation boundary: what stays human-approved.**
   - *Automated:* data profiling, family-grouped splitting, deterministic checks, two-judge grading, latency microbenchmarks, packaging, and canary rollback.
   - *Human-approved (insurer sign-off required):* business rules, escalation policy definitions (what requires a licensed agent), critical stress expectations, and production promotion.

## 3. Rollout, Monitoring & Feedback Loop

| Stage | Traffic | Exit Criteria | Rollback Trigger |
|---|---:|---|---|
| **1. Shadow mode** | 0% live (100% mirrored) | Compare candidate routes/replies against live frontier bot on real insurer transcripts; verify placeholder validity = 100%, p95 TTFT < 1.5 s, and zero critical unsupported claims | Any schema crash, PII leak, or critical flag |
| **2. Low-risk canary** | 5% → 20% routine workflows only | Hold repeat-contact rate, customer escalations, and complaints within agreed margin of frontier baseline | Any verified critical error pauses affected workflow automatically; instant rollback to last signed config/router bundle |
| **3. Gradual expansion** | Up to 80–90% routine + selected complex | Sustained cost-per-resolution advantage including human handoff costs | Escalation rate drift > +0.5 pp or p95 latency breach |

**Continuous learning without data leakage:** Reviewed, PII-redacted production failures are triaged to the cheapest effective layer (config fix → template fix → router threshold/training → prompt → LoRA retraining), added to a versioned **regression suite**, and gated before canary release. A separate **fresh holdout** is kept strictly outside the feedback loop to prevent silent overfitting.

## 4. What Breaks at Scale (Grounded in Our Measurements)

| Bottleneck | Observed Evidence in This Study | Architectural Mitigation |
|---|---|---|
| **1. Human handoff cost cliff** | At $1 per extra human contact, just **393 extra contacts per million** erase the hybrid's entire generation savings over `gpt-5.4-nano` (`$392/M`); +1% extra contacts costs **$10,000/M**. | Optimize escalation precision/recall *before* model compression; monitor repeat contacts and downstream resolution, not API spend alone. |
| **2. In-distribution routing illusion & register drift** | Keyword + 72-example router scored 81% on same-author dev cases but dropped to **73.3% recall / 32.0% unnecessary** on blind v1. Even our 2-stage semantic router hit **97.9% recall on English** (2.0% unnecessary on formal English) but dropped to **87.2% on Romanized Hinglish** (`docs/escalation_confirm_v2.md`). | Mandatory blind multi-register escalation gates per tenant; add borderline LLM triage or fine-tuned multilingual/Hinglish encoders when non-English or chat traffic is material. |
| **3. Fine-tuning regressions on compound requests** | Fine-tuned `Qwen3.5-4B` improved from 154 → 195/200 on routine Bitext, but **regressed from 6/12 → 2/12 on compound/boundary probes**, failing 4/4 two-task requests (`docs/validation_comparison.md`). | Evaluate compound requests separately before enabling any model for this route. |
| **4. GPU latency & capacity step-functions** | T4 FP16/NF4 with Transformers hit **1.52–5.40 s p95 TTFT** (failing the 1.5 s SLA) and 0.10–0.18 req/s/GPU; 5× peak-to-average forces discrete GPU steps ($365/GPU/mo + ops). | Use vLLM/TensorRT-LLM with prefix caching for the shared workflow prompt, shorten prompts, and size local GPUs only for the measured 7% routine fallback slice rather than 100% of traffic. |
| **5. Judge drift & lack of domain calibration** | GPT-5.4 and Qwen4-35B agreed on 49/60 locked dev answers ($\kappa = 0.40$), and Qwen passed 186/186 hybrid replies ($\kappa = 0$). | Pair deterministic checks with two independent judges as a sensitivity check; require periodic domain-expert audits on disputed and critical samples before expanding autonomy. |
| **6. Batch-size nondeterminism in quantized encoders** | Switching ONNX MiniLM from offline batched to single-request (`batch=1`) changed **5/200 routing decisions** (`docs/serving.md`). | Pin `batch=1` across offline evaluation, CI tests, and production serving; include route-determinism checks in the release gate. |
