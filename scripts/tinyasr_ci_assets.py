#!/usr/bin/env python3
"""Fetch pinned TinyASR/FLEURS smoke-test assets into a CI-only directory.

No model, transcript audio, or generated WAV is checked into the repository or
uploaded as an artifact. FLEURS is streamed from its pinned archive and reading
stops after the two referenced WAV members have been extracted.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

TINYASR_MODEL_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TINYASR_MODELS = {
    "en-fa.tzf.gz": (
        "026ec5da9f9eede7619f2c18e1fe2766a389dd6368f998572d2edc7cb9e36411",
        b"TZF3",
    ),
    "fa.tzf.gz": (
        "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f",
        b"TZF7",
    ),
    "silero_vad.onnx.gz": (
        "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        None,
    ),
}
FLEURS_AUDIO_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    f"{FLEURS_REVISION}/data/fa_ir/audio/dev.tar.gz"
)
FLEURS_TSV_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    f"{FLEURS_REVISION}/data/fa_ir/dev.tsv"
)
CLIPS = {
    "10686253278685371444.wav": "en-fa-persian.wav",
    "5358906310696567170.wav": "fa-persian.wav",
}


def download(url: str, target: Path, expected_sha256: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    digest = hashlib.sha256()
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "LocalHandy-TinyASR-CI/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response, partial.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        actual = digest.hexdigest()
        if expected_sha256 and actual.lower() != expected_sha256.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        partial.replace(target)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def fetch_models(root: Path) -> None:
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    for compressed_name, (expected_sha, magic) in TINYASR_MODELS.items():
        url = (
            "https://huggingface.co/TelegramMessenger/TinyASR/resolve/"
            f"{TINYASR_MODEL_REVISION}/models/{compressed_name}"
        )
        compressed = models_dir / compressed_name
        uncompressed = models_dir / compressed_name.removesuffix(".gz")
        print(f"Downloading pinned TinyASR asset: {url}", flush=True)
        download(url, compressed, expected_sha)
        with gzip.open(compressed, "rb") as source, uncompressed.open("wb") as out:
            shutil.copyfileobj(source, out)
        if magic is not None:
            with uncompressed.open("rb") as model:
                actual_magic = model.read(4)
            if actual_magic != magic:
                raise RuntimeError(
                    f"{uncompressed.name} has unexpected model header {actual_magic!r}; expected {magic!r}"
                )
        compressed.unlink()
        print(f"Verified and unpacked {uncompressed.name}", flush=True)


def extract_fleurs_clips(root: Path) -> None:
    audio_dir = root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    print("Google FLEURS attribution: Google Research, FLEURS, CC BY 4.0.", flush=True)
    print(f"Reference metadata: {FLEURS_TSV_URL}", flush=True)
    print(f"Streaming pinned Persian dev audio archive: {FLEURS_AUDIO_URL}", flush=True)
    request = urllib.request.Request(
        FLEURS_AUDIO_URL,
        headers={"User-Agent": "LocalHandy-TinyASR-CI/1.0"},
    )
    found: set[str] = set()
    with urllib.request.urlopen(request, timeout=600) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                member_filename = member.name.replace("\\", "/").rsplit("/", 1)[-1]
                for filename, output_name in CLIPS.items():
                    if filename in found or member_filename != filename:
                        continue
                    if not member.isfile():
                        raise RuntimeError(f"FLEURS member is not a regular file: {member.name}")
                    source = archive.extractfile(member)
                    if source is None:
                        raise RuntimeError(f"Could not read FLEURS archive member: {member.name}")
                    target = audio_dir / output_name
                    with source, target.open("wb") as out:
                        shutil.copyfileobj(source, out)
                    found.add(filename)
                    print(f"Fetched FLEURS clip {filename} -> {target.name}", flush=True)
                if len(found) == len(CLIPS):
                    break
    missing = sorted(set(CLIPS) - found)
    if missing:
        raise RuntimeError(
            "Pinned FLEURS archive did not contain the expected fa_ir dev clips: "
            + ", ".join(missing)
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fetch_models(root)
    extract_fleurs_clips(root)
    print("TinyASR CI assets are ready (runner-local only; no upload step).", flush=True)


if __name__ == "__main__":
    main()
