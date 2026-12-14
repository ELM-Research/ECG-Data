#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root. Use --refresh-cache if source metadata changed.
reviews=edit_rate_results
args=(
    --reviewers
    "$reviews/XT-112426-annotations-300.html"
    "$reviews/annotations-310a48edc549 (1).html"
    "$reviews/annotations-310a48edc549.html"
    "$@"
)

# Explicit reviews or a portable analysis supply their own reviewer data.
for arg in "$@"; do
    case "${arg%%=*}" in
        --from-analysis|--analysis|--reviewers) args=("$@") ;;
    esac
done

export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${PAPER_PYTHON:-} ]]; then
    python=("$PAPER_PYTHON")
else
    python=(uv run --no-sync python)
fi

"${python[@]}" -B -m ecg_data.analysis.software_v_human.paper_results "${args[@]}"
