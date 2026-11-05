.PHONY: install lint format test check download install-ci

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

CUDA_LIBS = $(shell uv run python -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))')