#!/usr/bin/env python3
"""Download and verify a published FORTNITEBALLS model."""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path


RELEASES_URL = "https://github.com/EgorLoshmanov/helmet-detection/releases/download"

# Each format is published as a release asset, not in Git history.
RELEASES: dict[str, dict[str, tuple[str, str]]] = {
    # version: format: (asset name, sha256)
    "v0.1.0": {
        "pt": (
            "helmet_detector_best.pt",
            "96c709bf5fdcdb7a3b2a5c18aa746218d3175aa58fc4c0983285ff66e4e25b58",
        ),
    },
    "v0.2.0": {
        "pt": (
            "helmet_detector_best.pt",
            "abc0764a859476d33757a8d2389e685d2db48bdd14bbdfbbff2f655d0c952a1b",
        ),
        "onnx": (
            "helmet_detector.onnx",
            "ed17d0c71fa5f351c4e9b10e6318e84e0902c08763b82e64d659a4f5b92b04ba",
        ),
        "rknn-fp16": (
            "helmet_detector_fp16.rknn",
            "72c5fdf379d0f9dced422e27689cb4a344b12b32c84bc188f91a8ce9fa271747",
        ),
    },
}
DEFAULT_VERSION = "v0.2.0"
DEFAULT_OUTPUTS = {
    "pt": Path("models/helmet_detector_best.pt"),
    "onnx": Path("models/helmet_detector.onnx"),
    "rknn-fp16": Path("models/helmet_detector_fp16.rknn"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--format", choices=tuple(DEFAULT_OUTPUTS), default="pt")
    parser.add_argument("--output", type=Path, help="Destination; defaults to models/<asset name>")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        choices=sorted(RELEASES),
        help=f"Release to download (default: {DEFAULT_VERSION}).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing invalid model file."
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.unlink(missing_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FORTNITEBALLS-model-downloader/1.0"},
    )
    print(f"Downloading {url}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open(
            "wb"
        ) as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
    except (OSError, urllib.error.URLError) as exc:
        temporary.unlink(missing_ok=True)
        raise SystemExit(f"Model download failed: {exc}") from exc
    actual = sha256_file(temporary)
    if actual != expected_sha256:
        temporary.unlink(missing_ok=True)
        raise SystemExit(
            "Downloaded model SHA-256 mismatch:\n"
            f"  expected: {expected_sha256}\n"
            f"  actual:   {actual}"
        )
    os.replace(temporary, destination)


def main() -> int:
    args = parse_args()
    if args.format not in RELEASES[args.version]:
        raise SystemExit(f"Release {args.version} has no {args.format} model")
    asset, expected = RELEASES[args.version][args.format]
    output = args.output or DEFAULT_OUTPUTS[args.format]
    url = f"{RELEASES_URL}/{args.version}/{asset}"
    if output.exists():
        actual = sha256_file(output)
        if actual == expected:
            print(f"Model is ready: {output}")
            print(f"SHA-256 verified: {actual}")
            return 0
        if not args.force:
            raise SystemExit(
                f"Existing model has an unexpected SHA-256: {actual}; "
                "rerun with --force to replace it"
            )

    download(url, output, expected)
    print(f"Model is ready: {output} ({args.version}, {args.format})")
    print(f"SHA-256 verified: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
