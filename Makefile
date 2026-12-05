.PHONY: test test-backend test-frontend lint format benchmark smoke

PYTHON ?= python

test: test-backend test-frontend

test-backend:
	$(PYTHON) -m pytest backend/tests -m "not integration" -q

test-frontend:
	dotnet test Ares.sln --configuration Release --verbosity normal

lint:
	$(PYTHON) -m ruff check backend

format:
	$(PYTHON) -m ruff format --check backend

benchmark:
	$(PYTHON) backend/scripts/run_security_benchmark.py

smoke:
	$(PYTHON) backend/scripts/ci_live_smoke_test.py
