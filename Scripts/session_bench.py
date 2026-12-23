#!/usr/bin/env python3
"""Measure client restarts, same-session reuse, idle release and compact job results."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

from jobs_smoke import Session, listening


def rss(process):
    """macOS ps resident set, not total accelerator or physical memory usage."""
    output = subprocess.check_output(["ps", "-p", str(process.pid), "-o", "rss="])
    return int(output) / 1024


def sizes(result):
    def count(obj):
        return len(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())
    return {"result_bytes": count(result), "structured_bytes": count(result["structuredContent"])}


def benchmark(args, root):
    mcp = args.bin / "irodori-mcp"
    direct = [mcp, "--models", args.models.resolve(), "--output", root / "audio"]
    socket = root / "mcp.sock"
    proxy = [mcp, "--connect", socket]
    line = dict(text="おはようございます。", seconds=1.5, seed=42)
    audio = None

    def speak(client, start):
        nonlocal audio
        result = client.tool("speak", **line)
        elapsed = time.monotonic() - start
        file = Path(result["files"][0]["path"])
        data = file.read_bytes()
        if audio is None:
            audio = data
        assert audio == data
        return round(elapsed, 5)

    def connect_and_speak(command):
        start = time.monotonic()
        with Session(command) as client:
            return speak(client, start)

    timings = {"fresh_stdio": [connect_and_speak(direct) for _ in range(args.rounds)]}
    with Session(direct) as client:
        speak(client, time.monotonic())
        timings["same_stdio"] = [speak(client, time.monotonic()) for _ in range(args.rounds)]
    with listening(direct, socket) as service:
        memory = {"start": rss(service)}
        cold = connect_and_speak(proxy)
        timings["fresh_proxy_warm_engine"] = [connect_and_speak(proxy) for _ in range(args.rounds)]
        memory["loaded"] = rss(service)
        with Session(proxy) as client:
            assert client.tool("info")["loaded"]
            end = time.monotonic() + 15
            while client.tool("info")["loaded"]:
                if time.monotonic() > end:
                    raise TimeoutError("Idle engine not released")
                time.sleep(0.1)
            time.sleep(0.25)
            memory["idle"] = rss(service)
        reload = connect_and_speak(proxy)
        with Session(proxy) as client:
            items = [dict(line, id=str(i)) for i in range(32)]
            batch = client.call("tools/call", {"name": "irodori_batch", "arguments": {"items": items}})
            start = time.monotonic()
            receipt = client.call("tools/call", {"name": "irodori_submit", "arguments": {"items": items}})
            accepted = time.monotonic() - start
            job = receipt["structuredContent"]["job_id"]
            first = None
            for page in client.follow(job):
                if first is None and page["events"]:
                    first = time.monotonic() - start
            elapsed = time.monotonic() - start
            assert page["state"] == "completed" and page["ready"] == 32
            status = client.call("tools/call", {"name": "irodori_status", "arguments": {"job_id": job, "limit": 32}})
            assert len(status["structuredContent"]["events"]) == 32
    return {
        "seconds": timings, "median_seconds": {k: median(v) for k, v in timings.items()},
        "proxy_cold_seconds": cold, "proxy_reload_seconds": reload, "backend_rss_mib": memory,
        "job_32_seconds": {"submit": accepted, "first": first, "complete": elapsed},
        "response_32": {"batch": sizes(batch), "receipt": sizes(receipt), "one_page": sizes(status)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Use a positive number of rounds")
    with tempfile.TemporaryDirectory(prefix="irodori-bench-", dir="/tmp") as root:
        print(json.dumps(benchmark(args, Path(root)), indent=2))
