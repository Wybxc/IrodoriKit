#!/usr/bin/env python3
"""Download pinned, hash-checked inference assets. No model code is executed."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def install(root, component, spec, verify):
    root = root / component
    def fetch(item):
        relative, expected = item
        dest = root / relative
        if dest.exists():
            if not verify or digest(dest) == expected:
                return
            raise ValueError(f"Unexpected existing file: {dest}. Move it aside before retrying.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            download = Path(tmp) / "download"
            print(f"Fetching {component}/{relative}", flush=True)
            subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "30",
                            "--proto", "=https", "-o", str(download), spec["url"] + relative], check=True)
            if digest(download) != expected:
                raise ValueError(f"SHA256 mismatch: {relative}")
            download.rename(dest)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, spec["files"].items()))
    for dest, source in spec.get("copies", {}).items():
        target = root / dest
        if target.exists():
            if verify and digest(target) != spec["files"][source]:
                raise ValueError(f"Unexpected existing file: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / source, target)
    print(f"Ready: {root}")


if __name__ == "__main__":
    manifest = json.loads(Path(__file__).with_name("models.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("components", nargs="+", choices=list(manifest))
    parser.add_argument("--root", type=Path, default=Path("models"))
    parser.add_argument("--verify", action="store_true", help="Rehash existing files too")
    args = parser.parse_args()
    for key in args.components:
        install(args.root, key, manifest[key], args.verify)
