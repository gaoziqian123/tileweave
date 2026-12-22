#!/bin/bash
# check.sh <dir with <block>.py> <block> <new output dir>      one block alone: static rules, compile, three small shapes on the simulator, FP64 reference, writes outside.
# No phone, under two minutes.  Exit 0 = passed, 1 = failed; on failure everything printed before FAIL can be sent to the LLM as it is.
D=$(cd "$(dirname "$0")" && pwd); exec "${PYTHON:-${TILELANG_ROOT:-$D/../../../tilelang}/.venv/bin/python}" -B "$D/check.py" "$@"
