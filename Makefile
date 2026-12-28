PY := .venv/bin/python

# Create the virtual environment and install Python and Node dependencies
install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements-dev.txt -e .
	cd frontend && npm ci

# Simulate data, train the platform model and build the database (about 2 minutes)
build:
	$(PY) -m fraudshield.cli build

# Download the real ULB dataset (144 MB), train and evaluate on it
benchmark-ulb:
	$(PY) -m fraudshield.cli benchmark ulb

# Same for PaySim (from Kaggle)
benchmark-paysim:
	$(PY) -m fraudshield.cli benchmark paysim

# Regenerate docs/EVALUATION_REPORT.md from the saved metrics
report:
	$(PY) -m fraudshield.cli report

# Compile the dashboard
web:
	cd frontend && npm run build

# Everything needed for a first run
bootstrap: install build web

# Serve the API and dashboard at http://127.0.0.1:8000
serve:
	$(PY) -m fraudshield.cli serve

# Lint and test
test:
	.venv/bin/ruff check src tests
	.venv/bin/pytest

.PHONY: install build benchmark-ulb benchmark-paysim report web bootstrap serve test
