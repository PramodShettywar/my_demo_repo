#!/bin/sh
# Build the model and database on first start; later starts reuse the artifacts volume.
set -e
if [ ! -f artifacts/fraudshield.db ]; then
  echo "First start: generating data and training models (about 2 minutes)"
  python -m fraudshield.cli build
fi
exec python -m fraudshield.cli serve --host 0.0.0.0 --port 8000
