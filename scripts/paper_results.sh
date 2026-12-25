#!/usr/bin/env bash
set -euo pipefail

# Build all paper figures, LaTeX tables, and CSVs directly into _EHJ_DH_NEW___AI_2027__Edit_Rate/generated.
# Run from the repository root. Use --refresh-cache if source metadata changed.
reviews=htmls
args=(
    --reviewers
    "$reviews/XT-112426-annotations-300.html"
    "$reviews/annotations-310a48edc549 (1).html"
    "$reviews/annotations-310a48edc549.html"
    "$@"
)

# Explicit reviews or a saved analysis directory supply their own reviewer data.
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
