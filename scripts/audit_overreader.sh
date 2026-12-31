#!/usr/bin/env bash
set -euo pipefail

# Audit AGH OverreaderID (placeholder/outlier check) and AnalysisSoftwareVersion (NO SERIAL deep-dive).
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${PAPER_PYTHON:-} ]]; then
    python=("$PAPER_PYTHON")
else
    python=(uv run --no-sync python)
fi

"${python[@]}" -B -m ecg_data.analysis.software_v_human.audit_agh_metadata "$@"
