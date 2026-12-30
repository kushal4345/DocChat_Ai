# Long-Document Summarization & Transformer Context Engineering

## 1. Why Naive Summarization Fails on Long Documents

Modern enterprise documents—such as 10-K financial filings, clinical trial protocols, M&A legal contracts, and 200-page engineering RFCs—frequently exceed effective LLM reasoning limits even when their raw token count technically fits inside a 128k-token context window. Passing an entire 80,000-token report in a single "Stuff" prompt causes three documented failure modes:
- **Attention Dilution ("Context Rot")**: Reasoning precision degrades sharply as distractor tokens accumulate.
- **Missing Granular Citations**: Single-pass summaries hallucinate page attributions or conflate metrics from separate chapters.
- **Hard Context Overflow**: Very long books or concatenated repositories exceed hard model token caps and fail with HTTP 400 errors.

## 2. Production Summarization Patterns

### 2.1 Map-Reduce Hierarchical Summarization

Map-Reduce breaks a long document into section-aware token-budgeted batches (e.g., 2,500 tokens per map unit, preserving original page ranges and section titles):
- **Map Phase (Parallel)**: Each batch is summarized concurrently via async LLM calls, extracting concise factual claims, key metrics, named entities, and exact page citations (`p. 12–14`).
- **Reduce Phase (Hierarchical)**: Partial summaries are merged into a cohesive structured report containing an Executive Summary, Section-by-Section Breakdown, Key Takeaways, and Risks/Open Questions. If the combined partial summaries still exceed the reduce token budget, reduction recurses hierarchically until it fits cleanly.

Map-Reduce achieves low wall-clock latency via concurrency (`O(log N)` sequential depth) and handles arbitrarily large documents cleanly. Its primary tradeoff is that subtle cross-chapter narrative callbacks may require careful prompt formatting during the Reduce phase.

### 2.2 Iterative Refine Summarization

Iterative Refine processes sections sequentially while maintaining a rolling draft summary:
1. Summarize Section 1 into `draft_1`.
2. Pass `(draft_1, Section 2)` to the LLM with instructions to refine, expand, or correct `draft_1` using new evidence from Section 2.
3. Repeat through Section N.

Refine produces exceptionally smooth narrative flow and catches evolving definitions across chapters (for example, a legal term amended in an addendum). Its tradeoff is sequential latency (`O(N)` steps) and potential recency bias if early facts are compressed too aggressively.

### 2.3 Query-Focused Summarization

In real enterprise workflows, users rarely want a generic book report; they ask targeted synthesis questions like *"Summarize all security compliance obligations and SLA penalties mentioned anywhere in this contract."* Query-Focused Summarization combines hybrid retrieval (with high top-k recall or section-level filtering) with Map-Reduce synthesis specifically conditioned on the user's focus objective, discarding irrelevant sections while retaining comprehensive citations for every relevant clause.

## 3. Comparative Benchmarks: Map-Reduce vs. Refine vs. Stuff

Based on internal evaluation benchmarks across 50 technical specifications averaging 42,000 tokens:
- **Stuff (Single Prompt)**: Fastest for documents under 6,000 tokens (avg latency 3.1s), but citation accuracy drops from 94% at 4k tokens to 61% at 40k tokens.
- **Map-Reduce (Parallel, concurrency=5)**: Scales effortlessly to 200,000+ tokens with avg latency 9.4s for 42k tokens and 92% citation accuracy.
- **Iterative Refine**: Highest narrative coherence score (4.7/5.0 human rating), avg latency 28.6s for 42k tokens, citation accuracy 88%.

## 4. Citation Grounding & Verification in Summaries

A production summarizer must never emit unverified claims. Every bullet point in the Executive Summary and Key Takeaways should reference concrete source anchors (e.g., `[Section 2.1, p. 3]`), allowing human reviewers to audit any summarized statistic against the underlying original document passage in a single click.
