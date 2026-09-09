.PHONY: up down build logs backend-shell frontend-shell test lint eval pull-models

up:
	docker compose up -d --build

down:
	docker compose down

build:
	docker compose build

logs:
	docker compose logs -f

backend-shell:
	docker compose exec backend /bin/bash

frontend-shell:
	docker compose exec frontend /bin/bash

test:
	docker compose exec backend pytest -v

lint:
	docker compose exec backend ruff check app

pull-models:
	./scripts/pull_ollama_models.sh

eval:
	python evaluation/ragas_eval.py
