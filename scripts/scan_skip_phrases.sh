#!/usr/bin/env bash
set -euo pipefail

# Scan AGH pairs.jsonl for residual ED-note or deferral statements before refreshing paper results.
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${PAPER_PYTHON:-} ]]; then
    python=("$PAPER_PYTHON")
else
    python=(uv run --no-sync python)
fi

"${python[@]}" -B -m ecg_data.analysis.software_v_human.scan_skip_phrases "$@"
