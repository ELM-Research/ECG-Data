#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on the machine with the saved classifications.
# Set HEED_ROOT or AGH_PATIENT_FIELD if your metadata path or identifier differs.
# Use --refresh-cache after changing source metadata.
# Use --from-analysis DIR to regenerate the paper from exported tables and trends.
analysis=src/ecg_data/analysis/software_v_human/results/llm_edits/paper_analysis
paper=_EHJ_DH_2027__Edit_Rate/generated
module=ecg_data.analysis.software_v_human
if [[ ${1:-} == --from-analysis ]]; then
    analysis=${2:?Supply the directory containing statistics.json and time_trends/trends.json}
    shift 2
else
    options=(--tables-only)
    if [[ ${1:-} == --refresh-cache ]]; then
        options+=(--refresh-cache)
        shift
    fi
    uv run --no-sync python -m "$module.plot_llm_edits" "${options[@]}" --output "$analysis" \
        --heed-root "${HEED_ROOT:-/p01/whan/data/HEED}" --agh-patient-field "${AGH_PATIENT_FIELD:-PatientID}" \
        --config src/ecg_data/analysis/config/llm_edits_sglang.yaml \
                 src/ecg_data/analysis/config/llm_edits_sglang2.yaml
fi

# Optionally append --reviewers followed by the three completed annotation HTML files.
uv run --no-sync python -m "$module.paper_results" --analysis "$analysis" --output "$paper" "$@"
