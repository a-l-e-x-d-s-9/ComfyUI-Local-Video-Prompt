#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "${COMFYUI_PYTHON:-python3}" deploy/install.py "$@"
