#!/usr/bin/env python3
"""Restore large files from the Arzu QR code navigation import."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(root, entry):
    target = root / entry["path"]
    if target.exists():
        if target.stat().st_size == entry["bytes"] and sha256(target) == entry["sha256"]:
            print(f"Verified existing file: {entry['path']}")
            return
        raise FileExistsError(f"Content differs at {entry['path']}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp_dir:
        assembled = Path(temp_dir) / "assembled"
        with assembled.open("wb") as output:
            for part in entry["parts"]:
                with (root / part["path"]).open("rb") as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        if assembled.stat().st_size != entry["bytes"] or sha256(assembled) != entry["sha256"]:
            raise ValueError(f"SHA-256 or file size differs for {entry['path']}")
        os.link(assembled, target)
    print(f"Restored and verified: {entry['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", metavar="REPOSITORY_PATH",
                        help="Restore only these paths. The default is all split files.")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    manifest = root / "data/manifests/arzu_qr_navigation_files.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    split_files = {entry["path"]: entry for entry in entries if "parts" in entry}
    for path in args.paths:
        if path not in split_files:
            parser.error(f"Unknown split file: {path}")

    for path in args.paths or split_files:
        restore(root, split_files[path])


if __name__ == "__main__":
    main()
