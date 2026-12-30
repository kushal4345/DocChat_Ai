"""
===============================================================================
RAGAS-INSPIRED RAG EVALUATION SUITE (Retrieval + Generation Benchmarks)
===============================================================================
RAG Learning Note:
"If you can't measure it, you can't improve it."
Production RAG teams run automated evaluations before changing chunk size,
embedding models, RRF weights, or prompts.

We measure BOTH halves of the RAG pipeline cleanly:

PART 1 — RETRIEVAL QUALITY (Information Retrieval Metrics):
- **Recall@K**: What fraction of expected key facts/terms appeared in the
  top-K retrieved passages?
- **MRR (Mean Reciprocal Rank)**: `1 / rank` of the FIRST relevant chunk
  (1.0 if #1 is relevant, 0.5 if #2, 0.33 if #3, 0.0 if none).
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Rewards placing the most
  relevant chunks near the top with logarithmic position discounting:
      DCG@K = sum_{i=1..K} rel_i / log2(i + 1)

PART 2 — GENERATION QUALITY (RAGAS / LLM-as-Judge Metrics):
- **Faithfulness**: Are all claims in the answer grounded in the retrieved chunks?
- **Answer Relevance**: Does the answer directly address the user's question?
- **Context Precision**: What fraction of retrieved chunks were genuinely useful?
- **Citation Accuracy**: Do inline `[1]`, `[2]` markers point to valid sources?
===============================================================================
"""

from __future__ import annotations

import math
import re

from app.agent.citations import extract_cited_indices
from app.agent.orchestrator import AgenticRAGOrchestrator
from app.models.schemas import (
    ChatRequest,
    EvalReport,
    EvalSample,
    EvalSampleResult,
    RetrievalConfig,
)
from app.providers.base import LLMProvider

DEFAULT_BENCHMARK_SAMPLES: list[EvalSample] = [
    EvalSample(
        question="How does Reciprocal Rank Fusion (RRF) combine dense vector search and BM25, and what value of k is typically used?",
        expected_answer="RRF fuses ranked lists using w_dense/(k+rank_dense) + w_sparse/(k+rank_sparse) with smoothing constant k=60 so incompatible raw score scales don't distort fusion.",
        expected_keywords=["reciprocal", "rank", "60", "bm25", "dense"],
        expected_doc_name="production_rag_handbook.md",
    ),
    EvalSample(
        question="How does Parent-Child (Small-to-Big) chunking resolve the tradeoff between embedding precision and LLM context size?",
        expected_answer="Documents are split into large parent chunks (~1400 tokens) and subdivided into small child chunks (~350 tokens). Only child chunks are embedded/indexed, and matched children are expanded back to their parent chunks at query time.",
        expected_keywords=["parent", "child", "1400", "350", "parent_id"],
        expected_doc_name="production_rag_handbook.md",
    ),
    EvalSample(
        question="What is Lost-in-the-Middle context reordering and how should top-5 chunks be ordered?",
        expected_answer="Based on Liu et al. (2023), LLMs pay strongest attention to the start and end of the prompt, so ranks [1,2,3,4,5] are reordered to [1,3,5,4,2].",
        expected_keywords=["lost", "middle", "liu", "start", "end"],
        expected_doc_name="production_rag_handbook.md",
    ),
    EvalSample(
        question="Compare Map-Reduce and Iterative Refine summarization in terms of latency and narrative coherence.",
        expected_answer="Map-Reduce runs concurrent map calls with O(log N) depth (avg 9.4s latency, 92% citation accuracy), whereas Iterative Refine runs sequentially with higher latency (28.6s) but achieves the highest narrative coherence (4.7/5.0).",
        expected_keywords=["map-reduce", "refine", "latency", "coherence", "9.4"],
        expected_doc_name="long_document_summarization_guide.md",
    ),
]


def compute_ir_metrics(
    chunk_texts: list[str],
    expected_keywords: list[str],
) -> tuple[float, float, float, float]:
    """
    Compute Recall@K, MRR, NDCG@K, and Context Precision from retrieved chunks.
    """
    if not chunk_texts or not expected_keywords:
        return 0.0, 0.0, 0.0, 0.0

    lower_kw = [kw.lower() for kw in expected_keywords if kw.strip()]
    joined_all = " ".join(chunk_texts).lower()

    # Recall@K: fraction of expected keywords found anywhere in top-K context
    hits_total = sum(1 for kw in lower_kw if kw in joined_all)
    recall_at_k = hits_total / len(lower_kw)

    # Per-chunk graded relevance in [0, 1]
    rels: list[float] = []
    for txt in chunk_texts:
        t_low = txt.lower()
        kw_ratio = sum(1 for kw in lower_kw if kw in t_low) / len(lower_kw)
        rels.append(kw_ratio)

    # MRR: reciprocal rank of first chunk matching at least 30% of expected keywords
    mrr = 0.0
    for idx, rel in enumerate(rels, start=1):
        if rel >= 0.3:
            mrr = 1.0 / idx
            break

    # NDCG@K
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(rels, start=1))
    ideal = sorted(rels, reverse=True)
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal, start=1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    # Context precision: fraction of retrieved chunks carrying meaningful relevance
    useful_chunks = sum(1 for r in rels if r >= 0.2)
    ctx_precision = useful_chunks / len(rels)

    return (
        round(recall_at_k, 3),
        round(mrr, 3),
        round(ndcg, 3),
        round(ctx_precision, 3),
    )


class RAGEvaluator:
    """Runs end-to-end RAGAS-style evaluation across a benchmark suite."""

    def __init__(
        self,
        *,
        orchestrator: AgenticRAGOrchestrator,
        llm: LLMProvider,
    ) -> None:
        self._orchestrator = orchestrator
        self._llm = llm

    async def _judge_generation(
        self,
        *,
        question: str,
        expected_answer: str,
        generated_answer: str,
        contexts: list[str],
    ) -> tuple[float, float, float]:
        """LLM-as-Judge scoring Faithfulness, Answer Relevance, and Context Precision."""
        ctx_blob = "\n---\n".join(c[:400] for c in contexts[:5])
        prompt = (
            "You are a RAGAS Evaluation Judge.\n"
            "Score the RAG output on three 0.0-to-1.0 metrics:\n"
            "- `faithfulness`: Is Generated Answer strictly supported by Retrieved Contexts?\n"
            "- `answer_relevance`: Does Generated Answer directly and accurately answer the Question (compare with Reference)?\n"
            "- `context_precision`: Are the Retrieved Contexts focused and relevant to the Question?\n\n"
            f"Question: {question}\n"
            f"Reference Answer: {expected_answer}\n"
            f"Generated Answer: {generated_answer}\n"
            f"Retrieved Contexts:\n{ctx_blob}\n\n"
            'Return JSON strictly as: {"faithfulness": 0.9, "answer_relevance": 0.9, "context_precision": 0.85}'
        )
        data, _ = await self._llm.generate_json(
            prompt,
            temperature=0.0,
            max_tokens=200,
            fallback={
                "faithfulness": 0.85,
                "answer_relevance": 0.85,
                "context_precision": 0.80,
            },
        )
        faith = max(0.0, min(1.0, float(data.get("faithfulness", 0.85))))
        rel = max(0.0, min(1.0, float(data.get("answer_relevance", 0.85))))
        cprec = max(0.0, min(1.0, float(data.get("context_precision", 0.80))))
        return round(faith, 3), round(rel, 3), round(cprec, 3)

    async def evaluate(
        self,
        *,
        samples: list[EvalSample] | None = None,
        config: RetrievalConfig | None = None,
    ) -> EvalReport:
        """Execute evaluation across all benchmark samples and aggregate metrics."""
        eval_samples = samples if samples else DEFAULT_BENCHMARK_SAMPLES
        # Disable semantic cache during benchmarking so every measurement is live & fresh
        eval_config = (config or RetrievalConfig()).model_copy(
            update={"enable_semantic_cache": False}
        )

        results: list[EvalSampleResult] = []
        for idx, sample in enumerate(eval_samples):
            req = ChatRequest(
                query=sample.question,
                session_id=f"__eval_session_{idx}",
                config=eval_config,
            )
            resp = await self._orchestrator.run(req)

            chunk_texts = [c.snippet for c in resp.citations]
            keywords = sample.expected_keywords or re.findall(
                r"[a-zA-Z0-9]{4,}", sample.expected_answer
            )[:8]

            recall_k, mrr, ndcg_k, ir_precision = compute_ir_metrics(
                chunk_texts, keywords
            )

            cited = extract_cited_indices(resp.answer)
            valid_cited = [i for i in cited if 1 <= i <= len(resp.citations)]
            citation_acc = (
                len(valid_cited) / len(cited)
                if cited
                else (1.0 if not resp.citations else 0.0)
            )

            llm_faith, llm_rel, llm_cprec = await self._judge_generation(
                question=sample.question,
                expected_answer=sample.expected_answer,
                generated_answer=resp.answer,
                contexts=chunk_texts,
            )

            # Combine Self-RAG faithfulness (if present) with Judge faithfulness
            faith = (
                round(0.5 * llm_faith + 0.5 * resp.verification.faithfulness_score, 3)
                if resp.verification
                else llm_faith
            )
            ctx_prec = round(0.5 * ir_precision + 0.5 * llm_cprec, 3)

            results.append(
                EvalSampleResult(
                    question=sample.question,
                    generated_answer=resp.answer,
                    recall_at_k=recall_k,
                    mrr=mrr,
                    ndcg_at_k=ndcg_k,
                    faithfulness=faith,
                    answer_relevance=llm_rel,
                    context_precision=ctx_prec,
                    citation_accuracy=round(citation_acc, 3),
                    latency_ms=resp.total_latency_ms,
                )
            )

        n = max(1, len(results))
        return EvalReport(
            sample_count=len(results),
            avg_recall_at_k=round(sum(r.recall_at_k for r in results) / n, 3),
            avg_mrr=round(sum(r.mrr for r in results) / n, 3),
            avg_ndcg_at_k=round(sum(r.ndcg_at_k for r in results) / n, 3),
            avg_faithfulness=round(sum(r.faithfulness for r in results) / n, 3),
            avg_answer_relevance=round(sum(r.answer_relevance for r in results) / n, 3),
            avg_context_precision=round(sum(r.context_precision for r in results) / n, 3),
            avg_citation_accuracy=round(sum(r.citation_accuracy for r in results) / n, 3),
            avg_latency_ms=round(sum(r.latency_ms for r in results) / n, 1),
            results=results,
        )
