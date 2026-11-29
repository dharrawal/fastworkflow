#!/usr/bin/env bash
# The ONE way to run the shared utterance generator's tests (bd fix-0iuo.23): on the CURRENT framework
# (~/rl/fastworkflow, its own venv), with this worktree's package attached by path to that framework's
# fastworkflow.train, no GPU, every tests/test_shared_utterances*.py file. Extra arguments go to pytest.
# The result must end with 0 skipped.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FRAMEWORK="${FASTWORKFLOW_ROOT:-$HOME/rl/fastworkflow}"
PY="$FRAMEWORK/.venv/bin/python"
cd "$HERE"
export CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH
exec "$PY" -I -c '
import sys
import fastworkflow, fastworkflow.train
here = sys.argv[1]
if fastworkflow.__file__.startswith(here):
    sys.exit("NO CURRENT FRAMEWORK: this interpreter imports the worktree fastworkflow: " + fastworkflow.__file__)
fastworkflow.train.__path__.append(here + "/fastworkflow/train")
import pytest
sys.exit(pytest.main(sys.argv[2:]))
' "$HERE" $(ls tests/test_shared_utterances*.py) -q -p no:cacheprovider --noconftest -rs -W ignore "$@"
