"""Download the pinned llama.cpp server and small language model at image build time.

Usage: fetch_slm.py DESTINATION. Standard library only; every file is checked by SHA-256.
"""
import hashlib
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

SERVER_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13683/llama-b13683-bin-ubuntu-x64.tar.gz"
SERVER_SHA256 = "1281913e3e54566a8bb2f2bea9303f9554cabe8139c88d84626abd00757f29c3"
MODEL_URL = "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf"
MODEL_SHA256 = "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"


def download(url: str, target: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:
        while block := response.read(1 << 20):
            digest.update(block)
            out.write(block)
    if digest.hexdigest() != sha256:
        target.unlink()
        raise SystemExit(f"Checksum mismatch for {url}")


def main(destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "llama.tar.gz"
    download(SERVER_URL, archive, SERVER_SHA256)
    unpacked = destination / "unpacked"
    with tarfile.open(archive) as tar:
        tar.extractall(unpacked, filter="data")
    server = next(unpacked.rglob("llama-server"))
    # The server loads its shared libraries from its own directory.
    shutil.move(str(server.parent), destination / "llama")
    shutil.rmtree(unpacked, ignore_errors=True)
    archive.unlink()
    download(MODEL_URL, destination / "model.gguf", MODEL_SHA256)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
