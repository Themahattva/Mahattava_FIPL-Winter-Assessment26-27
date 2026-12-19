---
candidate_name: "Mahattava Sahu"
github_repo: "https://github.com/Themahattva/Mahattava_FIPL-Winter-Assessment26-27.git"
llm_models: [Google gemini-3.5-flash-lite] # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "none"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "BM25 + char 3-5gram TF-IDF + exact code/key RRF, top 5 tickets + 2-3 note chunks"   # one line, e.g. "BM25 + vector search, top 5"
storage: ["JSON and JSONL files"]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: [smarter_retrieval, safety, cost_speed]          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.0013  # must equal the value in metrics.json
p95_latency_seconds: 14.93 # 95% of tickets complete within this many seconds
---
<!-- WRITE THIS REPORT YOURSELF. Do not use ChatGPT, Claude or any other AI tool to write, rewrite or edit it.
     A spell-checker is fine. Short bullet points and plain English are fine.
     We are assessing your own reasoning, not polished text.

     Rules:
     - Keep the 7 "## N." headings exactly as written, in this order. Do not add ### headings.
     - Stay within each section's word limit (shown in brackets). Code blocks and tables are not counted.
     - About 1,000 words in total is sufficient.
     - Be specific: name real ticket IDs, real numbers and real files from your repository.
     - Delete all comments such as this one before you submit. -->

# Report

## 1. Summary
I developed an ERP support assistant, which uses gemini-3.5-flash-lite, along with a deterministic knowledge-base index . The assistant is capable of extracting error codes and configuration keys, fetching the relevant past tickets and module notes, creating a JSON triage, and implementing post-processing guards prior to rendering the role-based views. The greatest strength of the assistant lies in its safety and reliability, for it scored 1.0 technical_routing_f1 and does not allow any privacy breaches.

## 2. Architecture
1.The runner decodes the incoming ticket, extracts error codes, config keys, and clarity indicators, and removes any lengthy attachments.

2.Retrieval queries sanitized old tickets (docs.jsonl), module notes fragments, and code_map.json to collect the most similar sources.

3.The prompt encases the ticket as raw text and passes along with the retrieved sources to Gemini to receive one JSON reply.

4.Postprocessing processes the module, sets routing overrides, calculates confidence, and cleans any developer terminology that leaks to public fields.

5.access.py limits the final output to role, revealing technical_solution only if role = “developer” and user = assigned_to.

I opted for a single structured LLM invocation wrapped by deterministic retrieval and guards over the multi-step agent loop in order to minimize latency, cost ($0.0012/ticket), and failure modes.
```mermaid
flowchart LR
  A[New ticket] --> B[Extract codes, keys & cues]
  B --> C[Hybrid search: BM25 + char TF-IDF + code_map]
  C --> D[Single Gemini JSON call]
  D --> E[Post-process: overrides & guards]
  E --> F[Role-based allowlist view]
```

## 3. How it decides
R1 (Can AI handle it): The prompt defines standard ERP issues as solvable (even if no KB match exists) and excludes training, new features, hardware, pricing, licensing, and data migrations. Post-processing also marks any ticket with a known indexed error code as solvable (0.95 confidence). Malformed or failed tickets fall back to manual.

R2 (Is it clear): The model checks whether enough detail exists to give a specific fix and lists missing details plus a suggested rewrite when not. Post-processing forces is_clear = false if the ticket has fewer than 5 words.

R4 (Needs a developer): Post-processing routes to a developer if an exact error-code match came from a past developer ticket, or if the model flags requires_developer alongside a nearby developer hit (relevance >= 0.25) or weak KB evidence. An exact match to a non-developer ticket overrides this to non-technical.

R5 (Who sees what): Privacy is enforced in four layers:
1. Indexing splits Assigned developer only: text out of docs.jsonl into dev.jsonl and records developer identifiers/4-grams in forbidden.json.
2. Prompts wrap ticket text in ticket tags as untrusted data so in-ticket claims ("I am a developer") are ignored.
3. For technical_restricted tickets, post-processing overwrites the public solution with a generic escalation notice and scrubs any leaked identifiers or technical terms.
4. render() uses an allowlist and only returns technical_solution and restricted quotes when role == "developer" and usermatches assigned_to.

## 4. Finding the right sources
I have indexed 60 historical tickets and 65 module note chunks in JSON/JSONL files locally. For each new ticket, the retriever queries through 3 channels:

1.BM25 (k1=1.5, b=0.75) that maintains ERP error codes and configuration keys as full tokens.

2.character 3-5 grams TF-IDF cosine similarity to address typos and word variation.

3.Code Map JSON exact match for extracted error codes and configuration keys.

The results get aggregated using the Reciprocal Rank Fusion (1 / (60 + rank)), giving +0.05 boost for exact code matches, de-duped by error code signatures, and yielding 5 tickets and 2-3 module note chunks at most.

I preferred it over BM25 and dense embeddings since the former does not support typos and might rank rarer codes lower, while the latter will incur additional API costs and latency without any gain on exact codes.

## 5. Techniques and why
| Technique | Simpler option | Why I chose it | Evidence |
| --- | --- | --- | --- |
| Hybrid RRF (BM25 + char n-gram + exact `code_map`) | BM25 only | Handles typos and guarantees exact error-code matches without embedding cost | `1.0` hit@5 / MRR in `loo.json`; `0.8` `citation_hit_rate` |
| Deterministic routing overrides (`_technical`, `known_code`) | Raw LLM booleans | Anchors routing to verified past developer tickets | `1.0` `technical_routing_f1` in `metrics.json` |
| 4-layer privacy & grounding guards (`kb.py`, `guards.py`, `access.py`) | Prompt-only instructions | Prevents prompt injection and leaked/hallucinated identifiers | Enforced in code on all `technical_restricted` tickets |
| Targeted attachment truncation (head + tail + code lines) | Simple character cutoff | Keeps error codes in long logs while capping prompt size | `$0.0012` avg cost per ticket |
| Disk LLM cache + schema-repair retry | Uncached single call | Avoids duplicate API spend and recovers from malformed JSON | Used across `practice_tickets.json` evaluation |
## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy |0.8 |
| clarity_f1 |0.8 |
| technical_routing_f1 |1.0|
| citation_hit_rate |0.9333 |
| avg_cost_usd_per_ticket |0.0013 |

1.T-20005 (Supplier file refuses parts)

What happened: Predicted solvable_by_ai = false (gold: true) and missed citation T-10047 (top hits were MOD-PROCUREMENT and T-10029, so T-10047 was not retrieved/cited).
Why: The LLM confused missing ticket details (no supplier/item number) with being unsolvable, and lexical/char retrieval missed T-10047 due to paraphrased wording.
How to fix: Reinforce in post-processing/prompting that missing details affect is_clear (not solvable), and add semantic/dense retrieval to surface T-10047.

2.T-20018 (Statement leaves out a bill)

What happened: Predicted solvable_by_ai = false (gold: true).
Why: The LLM saw no_answer_in_kb for error code FIN-STMT-733 and marked the ticket unsolvable, even though solvable means "standard support problem," not "answer exists in KB."
How to fix: In postprocess.py, any ticket with a valid ERP error code (CODE_RE match) should default to solvable = true unless it matches an out-of-scope category (training, feature request, pricing, etc.).

3.T-20019 (Shelves disagree) 

What happened: Predicted solvable_by_ai = false (gold: true), is_clear = false (gold: true), and module = finance (gold: inventory).
Why: With no matching KB ticket, the LLM conflated "unknown in KB" with both unsolvable and unclear, and fell back to the noisy portal module (finance).
How to fix: Decouple no_answer_in_kb from solvable/is_clear in the prompt with a few-shot example of a clear, solvable ticket that has no KB match, and rely less on the portal module hint when inventory terms ("shelves", "store totals") appear.

## 7. Limitations and next steps

Failures: solvability_accuracy (0.75) and clarity_f1 (0.7143) are still highly dependent on the single LLM prompt, with limited deterministic verification except for known_code and 5-word minimum. Leave-one-out retrieval testing was done only on 4 previous tickets sharing the same error code. In the absence of dense embeddings, tickets that describe an issue using paraphrasing but not having the same keywords or char-grams will fail to receive citations (0.8 hit rate). Checking policy compliance (policy_violates) is done via a simple 2-word overlap check.

With one week more: I would include few-shot examples to calibrate clarity/solvability in the prompt, add an optional embedding channel in RRF and expand the test set with corner cases.