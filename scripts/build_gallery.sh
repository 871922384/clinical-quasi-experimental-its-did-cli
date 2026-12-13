#!/usr/bin/env bash
# Regenerate the deterministic SVG gallery from the synthetic examples.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p gallery

if [[ -n "${CLINICAL_ITS_DID_CLI:-}" ]]; then
  read -r -a CLI <<< "$CLINICAL_ITS_DID_CLI"
elif command -v clinical-its-did >/dev/null 2>&1; then
  CLI=(clinical-its-did)
else
  export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
  CLI=(python3 -m clinical_its_did_cli)
fi

"${CLI[@]}" plot-its \
  --input examples/its_hand_hygiene_monthly.csv --post post --se ols \
  --title "Hand hygiene compliance: segmented regression" \
  --output gallery/its_hand_hygiene_ols.svg

"${CLI[@]}" plot-its \
  --input examples/its_hand_hygiene_monthly.csv --post post --se ar1-gls \
  --title "Hand hygiene compliance: AR(1) GLS" \
  --output gallery/its_hand_hygiene_ar1.svg

"${CLI[@]}" plot-its \
  --input examples/its_seasonal_antibiotic_ddd.csv --post post \
  --season-period 12 --se newey-west --max-lag 6 \
  --title "Antibiotic use: seasonal Newey-West fit" \
  --output gallery/its_antibiotic_seasonal.svg

"${CLI[@]}" plot-event-study \
  --input examples/did_readmission_panel.csv \
  --title "Readmission event study with pre-trend test" \
  --output gallery/event_study_readmission.svg

echo "gallery rebuilt"
