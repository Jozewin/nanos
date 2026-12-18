# Experimental nanos bridge

This local experiment connects the ALGO(n) workbench to a sibling nanos checkout through a small Ollama-compatible HTTP adapter. It is not a production runner or installer.

The bridge expects the nanos repository at `../../../nanos` relative to this directory. It listens only on `127.0.0.1:11435`; CORS permits `http://localhost:3000`, `http://127.0.0.1:3000`, `https://algoskills.in`, `https://www.algoskills.in`, and `https://algo-by-jason.vercel.app` (plus optional `ALGO_ALLOW_ORIGIN`), with Private Network Access preflight headers (`Access-Control-Allow-Private-Network: true`). It does not require a running Ollama service or access to Ollama's model storage.

Use the nanos `codex/algom-generation` branch at commit `8ec6c84` or a later compatible commit.

```sh
python3 ../nanos/scripts/install_model.py
cargo run --release --manifest-path experimental/nanos-bridge/Cargo.toml
npm run dev
```

In the workbench agent settings (on `https://algoskills.in` or `http://localhost:3000`), choose **Method 1: ALGO(m) (:11435)** (or enter `http://127.0.0.1:11435`) and select `qwen2.5-coder:1.5b` or `lfm3`. If Ollama (`11434`) is not running, the workspace and catalog also auto-detect `ALGO(m)` on `11435`.

## Native ALGO(m) Desktop Runners (macOS, Linux, Windows)

All three desktop runners use the ALGO logo from `experimental/nanos-bridge/assets/` (`ALGOm.icns`, `ALGOm.png`, `ALGOm.ico`), check/download `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` into `~/.nanos/models` (or `NANOS_MODEL_DIR`) with SHA-256 verification, and manage the local `algo-nanos-bridge` process on `127.0.0.1:11435`.

- **macOS (`macos/build-macos.sh`):**
  `sh experimental/nanos-bridge/macos/build-macos.sh` -> builds `experimental/nanos-bridge/macos/dist/ALGOm.app` (Cocoa + `ALGOm.icns`).
- **Linux (`linux/build-linux.sh`):**
  Requires `gtk+-3.0`, `libcurl`, and `pkg-config` (e.g. `sudo apt install build-essential pkg-config libgtk-3-dev libcurl4-openssl-dev`). Run `sh experimental/nanos-bridge/linux/build-linux.sh` -> builds `experimental/nanos-bridge/linux/dist/ALGOm/ALGOm` + `ALGOm.desktop` + `ALGOm.png`.
- **Windows (`windows/build-windows.ps1`):**
  Requires MSVC (`cl.exe` + `rc.exe`) or MinGW (`gcc.exe` + `windres.exe`). Run `powershell -ExecutionPolicy Bypass -File experimental/nanos-bridge/windows/build-windows.ps1` -> builds `experimental/nanos-bridge/windows/dist/ALGOm/ALGOm.exe` with embedded `ALGOm.ico`.

The installer downloads the default Qwen model into `~/.nanos/models` and checks its SHA-256 checksum. To avoid downloading it again, supply `--from-file /path/to/model.gguf`; the installer verifies and copies a compatible model into nanos storage. Set `NANOS_MODEL_DIR` for a different directory, or pass a GGUF path directly to the bridge.

## Reused ALGO(n) code

The workbench uses its existing `src/lib/algo-n/ollama.ts` client for connection checks, prompts, responses, and proposals. The bridge only translates its local HTTP requests to nanos inference. Proposals still pass through the existing direction and code validation in `src/lib/algo-n/guardrails.ts`, and learners must review and apply edits explicitly. Running learner code uses the existing browser worker or the existing `/api/algo-n/run` and `src/lib/algo-n/ec2-harness.ts` execution path; nanos does not replace the test harness.

The Ollama client and execution harness are unchanged. The existing endpoint guardrail and browser policy have a narrow experimental exception for the local bridge on port 11435; remote hosts remain blocked. No sandbox or proposal validation has been disabled.

Known limitations: nanos currently returns a complete response rather than token streaming. Structured Build requests use a constrained JSON grammar, and the existing ALGO(n) validation still checks proposed code. Generation stops at the model's end token or when the configured context fills; the bridge reports which happened. Model startup, CPU and GPU support, and security need further work before distribution. This bridge supports the Qwen ChatML prompt format and the named 1.5B model only.

Earlier local trial on the existing Mac: model discovery and the ALGO(n) Learn client returned an answer using the 1.5B model, but the response was incomplete and mixed Go and Python details. A Build proposal failed because the model did not produce the required JSON. The release bridge binary measured approximately 9 MiB on this machine, excluding the model and system libraries. Neither Windows nor Linux has been tested.

After the token and structured-output fixes, a local response generated 391 tokens and stopped at the model's end token. Using the workbench's reference context, nanos generated `split_words` proposals for Python, C++, Rust, Go, and Java; all passed the existing three step tests for their language. This is one step, not a guarantee for every proposal. A Learn request finished, though its explanation included inaccuracies.
