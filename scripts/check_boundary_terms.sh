#!/usr/bin/env bash
set -euo pipefail

pattern='WellAI|wellai|MIRAI|古井戸|koido|Google Drive|NDA|秘密保持契約|Confidential|調査報告書'

matches="$(git grep -n -I -E "$pattern" -- \
  . \
  ':(exclude).gitignore' \
  ':(exclude)HISTORICAL_RECORD.md' \
  ':(exclude)SECURITY_BOUNDARY.md' \
  ':(exclude)scripts/check_boundary_terms.sh' \
  ':(exclude).github/workflows/boundary-check.yml' || true)"

if [[ -n "$matches" ]]; then
  echo "Boundary check failed. Remove customer-specific or confidential terms:"
  echo "$matches"
  exit 1
fi

echo "Boundary check passed."
