#!/bin/bash
# pack.sh <new output dir> <name>=<block>:<dir with <block>.py> ...      e.g. pack.sh out a1=norm_out:runs/x/1 a2=norm_out:runs/x/2
# Checks every implementation (check.sh), then builds one phone package with all of them, the points, the expected hashes and the session plan.  No phone.
D=$(cd "$(dirname "$0")" && pwd); exec "${PYTHON:-${TILELANG_ROOT:-$D/../../../tilelang}/.venv/bin/python}" -B "$D/pack.py" "$@"
