#!/usr/bin/env bash
set -euo pipefail

# Run at the repository root. Use --refresh-cache if source metadata changed.
# To add reviews locally, copy edit_rate_results/ from the server and run
# bash scripts/paper_results.sh --from-analysis edit_rate_results --reviewers a.html b.html c.html
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${PAPER_PYTHON:-} ]]; then
    python=("$PAPER_PYTHON")
else
    python=(uv run --no-sync python)
fi

"${python[@]}" -B -m ecg_data.analysis.software_v_human.paper_results "$@"
