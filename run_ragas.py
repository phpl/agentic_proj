from __future__ import annotations

import json
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else "evaluation/golden_dataset.json"

    if not os.path.exists(dataset_path):
        logger.error("Dataset not found: %s", dataset_path)
        sys.exit(1)

    from bootstrap import init_graph, make_initial_state

    graph = init_graph(use_http_chroma=True)

    # Load dataset
    with open(dataset_path) as f:
        test_cases = json.load(f)

    # Run queries and collect results
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    logger.info("Running %d test cases through the agent graph...", len(test_cases))

    for case in test_cases:
        query = case["query"]
        force_intent = case.get("force_intent")
        initial_state = make_initial_state(query, force_intent)

        try:
            result = graph.invoke(initial_state)
            answer = result.get("hype_post") or result.get("final_response") or ""
            docs = result.get("retrieved_documents") or []
            context_texts = [d.get("content", "") for d in docs if d.get("content")]
        except Exception as e:
            logger.error("Failed to process query '%s': %s", query, e)
            answer = ""
            context_texts = []

        questions.append(query)
        answers.append(answer)
        contexts.append(context_texts if context_texts else ["No context retrieved"])
        ground_truths.append(" ".join(case.get("expected_answer_keywords", [])))

        logger.info("Processed: %s", query[:50])

    # Run RAGAS evaluation
    from evaluation.ragas_eval import RAGASEvaluator

    evaluator = RAGASEvaluator()
    logger.info("Running RAGAS evaluation...")

    results = evaluator.evaluate(
        questions=questions,
        answers=answers,
        contexts=contexts,
        ground_truths=ground_truths,
    )

    # Print results
    print("\n" + "=" * 60)
    print("RAGAS EVALUATION RESULTS")
    print("=" * 60)

    if "error" in results:
        print(f"Error: {results['error']}")
        print("\nInstall RAGAS with: pip install ragas datasets")
    else:
        for metric, score in results.items():
            if isinstance(score, (int, float)):
                print(f"{metric:25s}: {score:.4f}")
            else:
                print(f"{metric:25s}: {score}")

    print("=" * 60)


if __name__ == "__main__":
    main()
