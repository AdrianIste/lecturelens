.PHONY: install lint format test check download install-ci transcribe eval-asr chunks db-up db-down db-shell index search ask eval-retrieval eval-generation validate-judge eval-retrieval-rerank eval-retrieval-hybrid eval-retrieval-hybrid-rerank app api up down logs langchain-index eval-retrieval-langchain langchain-ask

CHUNK_SECONDS ?= 60
CHUNK_OVERLAP ?= 0

install:
	uv sync
install-ci:
	uv sync --no-group gpu
lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

check: lint test

download:
	uv run python -m lecturelens.download

transcribe:
	LD_LIBRARY_PATH=$(CUDA_LIBS) uv run python -m lecturelens.transcribe

eval-asr:
	uv run python -m lecturelens.evaluate_asr

chunks:
	uv run python -m lecturelens.chunking --seconds $(CHUNK_SECONDS) --overlap $(CHUNK_OVERLAP)

db-up:
	docker compose up -d db

db-down:
	docker compose down

db-shell:
	docker compose exec db sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

index:
	uv run python -m lecturelens.indexing	

search:
	uv run python -m lecturelens.search "$(Q)"

ask:
	uv run python -m lecturelens.generation "$(Q)"

eval-retrieval:
	uv run python -m lecturelens.evaluate_retrieval

eval-generation:
	uv run python -m lecturelens.evaluate_generation

validate-judge:
	uv run python -m lecturelens.validate_judge

eval-retrieval-rerank:
	uv run python -m lecturelens.evaluate_retrieval --rerank

eval-retrieval-hybrid:
	uv run python -m lecturelens.evaluate_retrieval --hybrid

eval-retrieval-hybrid-rerank:
	uv run python -m lecturelens.evaluate_retrieval --hybrid --rerank

app:
	uv run streamlit run src/lecturelens/app.py

api:
	uv run uvicorn lecturelens.api:app --port 8000

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f api app

langchain-index:
	uv run python -m lecturelens.langchain_rag index

eval-retrieval-langchain:
	uv run python -m lecturelens.evaluate_retrieval --langchain

langchain-ask:
	uv run python -m lecturelens.langchain_rag ask "$(Q)"

CUDA_LIBS = $(shell uv run python -c 'import nvidia.cublas.lib, nvidia.cudnn.lib; print(list(nvidia.cublas.lib.__path__)[0] + ":" + list(nvidia.cudnn.lib.__path__)[0])')