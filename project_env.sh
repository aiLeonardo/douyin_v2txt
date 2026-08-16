#!/usr/bin/env sh
# Run uv with every project dependency cache kept inside this repository.

set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CACHE_DIR="$PROJECT_DIR/.cache"

export UV_CACHE_DIR="$CACHE_DIR/uv"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
export UV_MANAGED_PYTHON=1
export PYTHONPYCACHEPREFIX="$CACHE_DIR/pycache"

exec uv "$@"
