.PHONY: install lint fmt typecheck test e2e eval eval-naive seed demo serve worker report up down load-test check

install:      ## install locked dependencies (incl. dev)
	uv sync

lint:
	uv run ruff check src tests scripts

fmt:
	uv run ruff format src tests scripts && uv run ruff check --fix src tests scripts

typecheck:
	uv run mypy

test:         ## unit tests + 18 scenarios with the deterministic model (no LLM needed)
	uv run pytest

e2e:          ## 18 scenarios against the local model (needs `ollama serve`)
	uv run pytest -m e2e -v

eval:         ## scenario suite against the local model, 3 repeats, pass rates
	uv run refund-agent eval --repeat 3

eval-naive:
	uv run refund-agent eval --model naive

seed:
	uv run refund-agent seed

demo: seed    ## an over-limit refund with an inline approval prompt
	uv run refund-agent run "My monitor from ORD-1004 arrived with a cracked screen, please refund." --approve-inline

serve:
	uv run refund-agent serve

worker:
	uv run refund-agent worker

report:
	uv run refund-agent report

up:           ## full stack: postgres, redis, phoenix, api, workers
	docker compose up -d --build

down:
	docker compose down

load-test:    ## 20 parallel requests (5 for one order) against a running API
	uv run python scripts/load_test.py

check: lint typecheck test
