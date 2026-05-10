# Historical Record

This repository is preserved as a Cor.株式会社 independent local voice reception project.

## Position

- Repository: `Cor-Incorporated/local-voice-reception`
- Public repository created on GitHub: 2026-02-02
- Initial commit subject: `feat: Initial implementation of Local Voice Reception AI`
- Initial commit author: `Terada Kousuke <company@cor-jp.com>`

This repository predates the `milaos-realtime-avatar` repository observed in the local investigation. It is maintained as a separate codebase and should not receive code, prompts, assets, logs, or customer-specific materials from `milaos-realtime-avatar`.

## Scope

The project implements a local voice reception workflow with:

- Offline STT
- Local LLM integration
- Local TTS integration
- Gradio UI
- Local RAG-style knowledge lookup

These are general architecture patterns. Any customer-specific data, prompts, sample audio, production logs, or private documents must remain outside this repository.

## Boundary

Allowed in this repository:

- Source code written for this project
- Generic examples
- Public OSS dependency references
- Documentation that does not disclose customer-specific information

Not allowed in this repository:

- Customer-provided prompts, datasets, logs, recordings, model weights, or assets
- `milaos-realtime-avatar` source files copied into this repository
- Private chat logs, contract materials, or negotiation notes
- Google Drive / cloud storage URLs for customer-provided materials
- Generated investigation reports containing confidential recipient/context details

## Provenance Rule

If code is moved into this repository in the future, record:

- Source repository
- Source commit hash
- Files copied or rewritten
- Whether the source is Cor. independent, third-party OSS, or customer-specific
- Reviewer approval date

When in doubt, do not copy. Reimplement from a generic requirement instead.
