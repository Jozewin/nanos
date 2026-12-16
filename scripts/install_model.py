#!/usr/bin/env python3
"""Install the default nanos GGUF model without requiring Ollama."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

FILE_NAME = "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
URL = "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/" + FILE_NAME
FAST_FILE_NAME = "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
FAST_URL = "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/" + FAST_FILE_NAME
# Official Qwen GGUFs and compatible weights distributed by Ollama.
VALID_SHA256 = {
    "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046",
    "29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104",
}
FAST_VALID_SHA256 = {
    "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32",
}


def verify(path: Path, valid_hashes: set[str] | None = None) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        if source.read(4) != b"GGUF":
            raise ValueError("The file is not a GGUF model.")
        source.seek(0)
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    expected = valid_hashes if valid_hashes is not None else VALID_SHA256
    if digest.hexdigest() not in expected:
        raise ValueError("Model checksum did not match a supported Qwen Coder GGUF file.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Install Qwen 2.5 Coder 1.5B (or fast 0.5B) for nanos.")
    parser.add_argument("--from-file", type=Path, help="Copy an existing compatible GGUF file instead of downloading it")
    parser.add_argument("--fast", action="store_true", help="Install the smaller, faster 0.5B model (~469 MB) for low-spec 4-8 GB CPU PCs")
    parser.add_argument("--model", choices=["1.5b", "0.5b"], default=None, help="Select model profile (default: 1.5b)")
    parser.add_argument("--model-dir", type=Path, default=Path(os.environ.get("NANOS_MODEL_DIR", Path.home() / ".nanos" / "models")))
    args = parser.parse_args()
    use_fast = bool(args.fast or args.model == "0.5b")
    file_name = FAST_FILE_NAME if use_fast else FILE_NAME
    download_url = FAST_URL if use_fast else URL
    valid_hashes = FAST_VALID_SHA256 if use_fast else VALID_SHA256
    label = "Qwen 2.5 Coder 0.5B (about 469 MB)" if use_fast else "Qwen 2.5 Coder 1.5B (about 1.1 GB)"
    target = args.model_dir / file_name
    args.model_dir.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify(target, valid_hashes)
        print(f"Model already installed: {target}")
        return 0
    fd, tmp_name = tempfile.mkstemp(prefix=".qwen-download-", suffix=".part", dir=args.model_dir)
    os.close(fd)
    temporary = Path(tmp_name)
    try:
        if args.from_file:
            print("Copying the existing model into nanos storage...")
            shutil.copyfile(args.from_file, temporary)
        else:
            print(f"Downloading {label}...")
            with urllib.request.urlopen(download_url, timeout=60) as source, temporary.open("wb") as output:
                total = int(source.headers.get("Content-Length", 0))
                downloaded = 0
                while chunk := source.read(4 * 1024 * 1024):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        print(f"\rDownloaded {downloaded * 100 // total}%", end="", flush=True)
                print()
        print("Verifying model checksum...")
        verify(temporary, valid_hashes)
        os.replace(temporary, target)
        print(f"Model installed: {target}")
        return 0
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print(f"Model installation failed: {error}", file=sys.stderr)
        sys.exit(1)
