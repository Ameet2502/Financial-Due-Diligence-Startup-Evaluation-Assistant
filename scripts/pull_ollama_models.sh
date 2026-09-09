#!/usr/bin/env bash
# Pulls the Ollama models this project depends on.
# Usage: ./scripts/pull_ollama_models.sh
set -euo pipefail

OLLAMA_HOST="${OLLAMA_BASE_URL:-http://localhost:11434}"
MODELS=("nomic-embed-text" "llama3")

for model in "${MODELS[@]}"; do
    echo "Pulling ${model} from ${OLLAMA_HOST}..."
    curl -sf "${OLLAMA_HOST}/api/pull" -d "{\"name\": \"${model}\"}"
    echo
done

echo "All models pulled successfully."
