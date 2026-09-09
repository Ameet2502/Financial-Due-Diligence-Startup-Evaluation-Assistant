# Evaluation

Standalone RAGAS evaluation harness — intentionally decoupled from the
backend service so it can be run ad hoc or in CI without pulling
eval-only dependencies into the production image.

Metrics: Context Precision, Context Recall, Faithfulness, computed against
a golden question/ground-truth dataset (`golden_dataset.json`).

## Usage

```bash
pip install -r evaluation/requirements.txt
export BACKEND_API_URL=http://localhost:8000   # or http://backend:8000 inside the compose network
export OLLAMA_BASE_URL=http://localhost:11434
python evaluation/ragas_eval.py --dataset evaluation/golden_dataset.json
```

Replace the placeholder `ground_truth` values in `golden_dataset.json` with
answers you've verified against your own ingested documents before trusting
the scores — RAGAS measures faithfulness/precision/recall *relative to your
reference answers*, so a wrong reference produces a misleading score.

The script queries the live backend (not internal modules), so it measures
end-to-end behavior — ingest your documents into the running stack first.
