from __future__ import annotations

import logging
import os
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class RAGASEvaluator:

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dict[str, Any]:
        try:
            from openai import OpenAI
            from ragas import EvaluationDataset, SingleTurnSample
            from ragas import evaluate as ragas_evaluate
            from ragas.llms import llm_factory
            from ragas.metrics import Faithfulness
        except ImportError:
            logger.warning(
                "RAGAS dependencies not installed. "
                "Install with: pip install -e '.[eval]'"
            )
            return {
                "error": "ragas is not installed. "
                "Install with: pip install -e '.[eval]'"
            }

        # Use a separate model for RAGAS evaluation — larger models handle
        # structured output much better. Falls back to the agent model.
        ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ragas_model = os.getenv("RAGAS_MODEL", os.getenv("OLLAMA_MODEL", "llama3.1"))

        client = OpenAI(
            api_key="ollama",
            base_url=f"{ollama_base_url}/v1",
        )
        llm = llm_factory(ragas_model, provider="openai", client=client)

        # Faithfulness only — smaller models struggle with the structured
        # output required by ContextPrecision/ContextRecall, and
        # AnswerRelevancy needs embeddings.
        metrics = [
            Faithfulness(llm=llm),
        ]

        # Skip samples with no real context (edge cases) — RAGAS can't
        # evaluate faithfulness without retrieved documents.
        samples = []
        for q, a, ctx, gt in zip(questions, answers, contexts, ground_truths):
            if ctx == ["No context retrieved"] or not a.strip():
                logger.info("Skipping RAGAS eval for: %s (no context)", q[:50])
                continue
            # Truncate long answers to avoid token limit issues
            truncated_answer = a[:2000] if len(a) > 2000 else a
            samples.append(
                SingleTurnSample(
                    user_input=q,
                    response=truncated_answer,
                    retrieved_contexts=ctx,
                    reference=gt,
                )
            )

        if not samples:
            return {"error": "No valid samples for RAGAS evaluation"}

        logger.info("Evaluating %d samples with RAGAS Faithfulness...", len(samples))
        dataset = EvaluationDataset(samples=samples)

        result = ragas_evaluate(dataset=dataset, metrics=metrics, llm=llm)

        # Extract scores — v0.4 result object uses .scores attribute
        try:
            scores = result.scores
        except AttributeError:
            scores = None

        output: Dict[str, Any] = {}

        # Get aggregate scores
        for metric in metrics:
            metric_name = metric.name
            try:
                col = result.to_pandas()[metric_name]
                valid = col.dropna()
                if len(valid) > 0:
                    output[metric_name] = float(valid.mean())
                else:
                    output[metric_name] = "N/A (all samples failed)"
            except Exception:
                output[metric_name] = "N/A"

        output["samples_evaluated"] = len(samples)
        return output
