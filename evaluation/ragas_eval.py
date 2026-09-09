"""Standalone RAGAS evaluation script.

Runs against the *live* backend API (not internal modules) so it measures
the same behavior a real user would get - the same reason the frontend is
kept as a thin HTTP client. Computes Context Precision, Context Recall, and
Faithfulness against a golden question/ground-truth dataset.

NOTE ON API STABILITY: `ragas` has changed its evaluation-dataset shape
across recent releases (this was written against the 0.2.x
`EvaluationDataset` / `SingleTurnSample` field names - user_input, response,
retrieved_contexts, reference). If the installed version differs, check
`ragas.dataset_schema` for the current field names before trusting a
result of 0.0 across the board, which usually means a schema mismatch
rather than a genuinely bad pipeline.

Usage:
    python evaluation/ragas_eval.py --dataset evaluation/golden_dataset.json
"""

import argparse
import json
import logging
import os

import requests
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import context_precision, context_recall, faithfulness

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

BACKEND_API_URL = os.environ.get("BACKEND_API_URL", "http://localhost:8000")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
JUDGE_LLM_MODEL = os.environ.get("RAGAS_JUDGE_LLM", "llama3")
JUDGE_EMBEDDING_MODEL = os.environ.get("RAGAS_JUDGE_EMBEDDING_MODEL", "nomic-embed-text")


def load_golden_dataset(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def collect_samples(golden_items: list[dict]) -> list[dict]:
    samples = []
    for item in golden_items:
        question = item["question"]
        logger.info("Querying backend for: %s", question)
        response = requests.post(
            f"{BACKEND_API_URL}/api/v1/query", json={"question": question}, timeout=180
        )
        response.raise_for_status()
        payload = response.json()

        samples.append(
            {
                "user_input": question,
                "response": payload["answer"],
                "retrieved_contexts": [source["snippet"] for source in payload["sources"]],
                "reference": item["ground_truth"],
            }
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAGAS evaluation for the Financial DD RAG assistant."
    )
    parser.add_argument("--dataset", default="evaluation/golden_dataset.json")
    parser.add_argument("--output", default="evaluation/ragas_report.json")
    args = parser.parse_args()

    golden_items = load_golden_dataset(args.dataset)
    samples = collect_samples(golden_items)
    dataset = EvaluationDataset.from_list(samples)

    # Judge model runs locally via Ollama too, consistent with the
    # project's data-privacy requirement - no calls to a hosted API.
    judge_chat_model = ChatOllama(model=JUDGE_LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0.0)
    judge_llm = LangchainLLMWrapper(judge_chat_model)
    judge_embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(model=JUDGE_EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
    )

    logger.info("Running RAGAS evaluation over %d samples...", len(samples))
    result = evaluate(
        dataset=dataset,
        metrics=[context_precision, context_recall, faithfulness],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    report = result.to_pandas()
    report.to_json(args.output, orient="records", indent=2)
    logger.info("Wrote per-sample report to %s", args.output)
    logger.info("Aggregate scores: %s", result)


if __name__ == "__main__":
    main()
