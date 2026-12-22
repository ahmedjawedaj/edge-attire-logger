#!/usr/bin/env bash
# Linux/macOS entry point. All model/converter pins come from manifests/models.json.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${EDGELOG_MODEL_PYTHON:-python3}" "$SCRIPT_DIR/prepare_models.py" "$@"
