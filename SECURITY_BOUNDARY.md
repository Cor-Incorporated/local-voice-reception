# Security Boundary

This repository is intended for Cor.株式会社 independent local voice reception work. It must stay free of customer-specific confidential information.

## Operational Rules

- Keep examples generic.
- Do not commit customer-provided prompts, datasets, logs, recordings, or avatars.
- Do not copy code from customer-managed repositories.
- Do not commit contract drafts, NDAs, external chat logs, or cloud-storage links.
- Store sensitive work logs outside this repository.

## Current Guardrail

CI runs `scripts/check_boundary_terms.sh` to block common customer-specific terms in code, tests, and docs. Governance files and the checker itself are excluded so they can document the boundary.
