# Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## Project Information

- **Repository:** https://github.com/PandiaJason/nanos
- **License:** Apache License 2.0 ([LICENSE](./LICENSE))
- **Signed Artifacts:** `ALGOm.exe` and `algo-nanos-bridge.exe` (packaged in `ALGOm-windows-x86_64.zip`), built from `.github/workflows/algom-release.yml` on GitHub-hosted runners.

## Signing Team Roles

- **Author:** `@PandiaJason`
- **Reviewer:** `@PandiaJason`
- **Approver:** `@PandiaJason`

All commits, releases, and signing approvals are protected by GitHub two-factor authentication (2FA) and built exclusively from public GitHub Actions workflows.

## Privacy Policy

`ALGOm.exe` and `algo-nanos-bridge.exe` run local AI inference on loopback (`127.0.0.1:11435`) for the ALGO(n) learning platform (`https://algoskills.in`).

- The executables do **not** collect telemetry, analytics, or personal data.
- Learner prompts and local model inference stay strictly on the user's device.
- Network requests are only made when the user explicitly clicks to download a local model file (e.g., from Hugging Face) or when their browser on `algoskills.in` communicates with `127.0.0.1:11435`.
