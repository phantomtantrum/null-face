#!/bin/bash
# FaceCloak without a preview window. Stop: Ctrl+C or close this Terminal window.
exec "$(dirname "$0")/run.command" --no-preview "$@"
