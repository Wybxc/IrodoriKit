"""Maintainers only. Package an expanded, staged decoder repository without network access."""
import argparse
import gzip
import hashlib
import json
import re
import subprocess
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--version", required=True)
parser.add_argument("--converter", required=True, help="Full Git revision of optimize_decoder.py")
parser.add_argument("--tested", action="append", required=True)
args = parser.parse_args()
root = args.directory
if not re.fullmatch(r"\d+\.\d+\.\d+", args.version) or not re.fullmatch("[a-f0-9]{40}", args.converter):
    parser.error("Expected X.Y.Z and a full converter revision")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def files(component):
    return sorted(p for p in (root / component).rglob("*") if p.is_file() and not p.name.startswith("."))


graphs = ["decoder_stage_0", "decoder-stage1", "decoder_stage_2_2d_fixed_w128",
          "decoder_stage_2_2d_fixed_w768", "decoder_stage_3_2d_fixed_w576", "decoder_stage_3_2d_fixed_w1536"]
paths = files("standard")
expected = {root / "standard" / (graph + ".mlmodelc") / name for graph in graphs
            for name in ("coremldata.bin", "model.mil", "weights/weight.bin", "metadata.json", "analytics/coremldata.bin")}
if set(paths) != expected or any(p.is_symlink() or not p.stat().st_size for p in paths):
    parser.error("Expected six complete local compiled graphs")
checksums = {p.relative_to(root).as_posix(): digest(p) for p in paths}
identity = "".join(f"{value}  {key}\n" for key, value in sorted(checksums.items()))
manifest = {
    "schema_version": 1, "id": "irodorikit-dacvae-coreml", "version": args.version,
    "codec_id": "dacvae-48khz-v1", "type": "standard", "sample_rate": 48000, "precision": "fp16",
    "source": {"repository": "AILogDev/Irodori-TTS-v5-Small-MF-CoreML", "revision": "v0.1.0",
               "commit": "4dfcd5888e17ae8158e746dd6441a4103da42e63"},
    "optimizations": ["polyphase-stage1", "polyphase-stage2", "stage3-w576"],
    "stage3_windows": [576, 1536], "minimum_macos": "15.0",
    "compiler": subprocess.check_output(["xcodebuild", "-version"], text=True).strip(),
    "build_macos": subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip(),
    "converter_revision": args.converter, "coremltools": "9.0", "tested": args.tested,
    "files": checksums, "fingerprint": hashlib.sha256(identity.encode()).hexdigest()
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
archive = root / "archives/standard-macos.tar.gz"
archive.parent.mkdir(exist_ok=True)
licenses = files("LICENSES")
if not licenses or not (root / "NOTICE").is_file():
    parser.error("Include the source notices and licenses")
with gzip.GzipFile(str(archive), mode="wb", mtime=0, compresslevel=6) as stream:
    with tarfile.open(fileobj=stream, mode="w") as tar:
        for path in [root / "manifest.json", root / "NOTICE", *licenses, *paths]:
            entry = tarfile.TarInfo(path.relative_to(root).as_posix())
            entry.size = path.stat().st_size
            with path.open("rb") as content:
                tar.addfile(entry, content)
archive.with_suffix(".gz.sha256").write_text(f"{digest(archive)}  {archive.name}\n")
print(manifest["fingerprint"], digest(archive))
