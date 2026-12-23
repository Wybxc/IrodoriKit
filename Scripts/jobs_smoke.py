#!/usr/bin/env python3
"""Black-box tests for stdio, shared service and CLI. Requires prepared local models."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import select
import subprocess
import tempfile
import time
import wave


class Session:
    def __init__(self, args):
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.number = 0
        self.notifications = []
        self.buffer = b""
        self.init = self.call("initialize", {
            "protocolVersion": "2025-11-25",
            "capabilities": {"tasks": {"list": {}, "cancel": {}}},
            "clientInfo": {"name": "job-test", "version": "1"},
        })
        self.send("notifications/initialized", {})

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            raise
        assert self.proc.returncode == 0, self.proc.returncode
        for line in (self.buffer + self.proc.stdout.read()).splitlines():
            assert json.loads(line)["jsonrpc"] == "2.0"
        self.proc.stdout.close()

    def read(self):
        while b"\n" not in self.buffer:
            if not select.select([self.proc.stdout], [], [], 60)[0]:
                raise TimeoutError("MCP response timed out")
            data = os.read(self.proc.stdout.fileno(), 65536)
            if not data:
                raise RuntimeError(f"MCP closed the stream (code {self.proc.poll()})")
            self.buffer += data
        row, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(row)

    def send(self, method, params, number=None):
        message = dict(jsonrpc="2.0", method=method, params=params)
        if number is not None:
            message["id"] = number
        self.proc.stdin.write(json.dumps(message, ensure_ascii=False).encode() + b"\n")

    def call(self, method, params):
        self.number += 1
        self.send(method, params, self.number)
        while True:
            message = self.read()
            if message.get("id") == self.number:
                if "error" in message:
                    raise RuntimeError(message["error"])
                return message["result"]
            self.notifications.append(message)

    def tool(self, name, **args):
        result = self.call("tools/call", {"name": f"irodori_{name}", "arguments": args})
        if result.get("isError"):
            raise RuntimeError(result["content"])
        return result["structuredContent"]

    def follow(self, job, after=0):
        while True:
            page = self.tool("status", job_id=job, after=after, limit=8, wait_ms=5000)
            for event in page["events"]:
                after += 1
                assert event["seq"] == after
            assert page["next_cursor"] == after
            yield page
            if page["state"] not in ("queued", "running", "cancelling") and not page["has_more"]:
                break


def line(index, **kwargs):
    return dict(text="おはようございます。", speaker="host", line_id=str(index),
                seed=index, seconds=1.5, **kwargs)


def check_file(status, event):
    path = Path(status["directory"]) / event["file"]
    with wave.open(str(path)) as audio:
        assert audio.getframerate() == status["sample_rate"]
        assert audio.getnframes() == event["frames"]
        assert len(audio.readframes(event["frames"])) == 2 * event["frames"]
    return path


def stdio(command, plans, cli):
    items = [line(i) for i in range(12)]
    plan = plans / "round.jsonl"
    plan.write_text("".join(json.dumps(item) + "\n" for item in items))
    with Session(command) as server:
        tools = {t["name"] for t in server.call("tools/list", {})["tools"]}
        assert tools == {"irodori_" + n for n in ("speak", "info", "batch", "submit", "status", "cancel")}
        assert not server.tool("info")["loaded"]
        receipt = server.tool("submit", plan=plan.name, request_id="round", analyze=True)
        job = receipt["job_id"]
        assert receipt["total"] == 12
        assert server.tool("submit", items=items, request_id="round", analyze=True)["job_id"] == job
        plan.write_text(json.dumps([line(100)]))
        try:
            server.tool("submit", plan=plan.name, request_id="round", analyze=True)
        except RuntimeError as error:
            assert "conflict" in str(error)
        else:
            raise AssertionError("request_id must not silently change inputs")
        page = next(server.follow(job))
        path = check_file(page, page["events"][0])
        first = path.stat().st_mtime_ns
        assert 0 < page["ready"] < 12
    # EOF pauses a private server. A second process replays only unfinished work.
    between = cli("status", "--job-id", job)
    assert between["state"] == "queued" and between["ready"] < 12, between
    with Session(command) as server:
        last = list(server.follow(job))[-1]
        assert last["state"] == "completed" and last["ready"] == 12, last
        assert path.stat().st_mtime_ns == first
        events = [json.loads(row) for row in Path(last["results"]).read_text().splitlines()]
        assert [e["index"] for e in events] == list(range(12))
        assert [e["seq"] for e in events] == list(range(1, 13))
        assert server.tool("status", job_id=job, limit=2)["events"] == events[:2]
        assert server.tool("status", job_id=job, after=2, limit=2)["events"] == events[2:4]
        assert server.tool("submit", items=items, request_id="round", analyze=True)["job_id"] == job
        detail = json.loads((path.parent / "metrics" / "0000.json").read_text())
        assert detail["take"]["speaker_version"] == "1" and "analysis" in detail
        changed = dict(line(0, take_id="B", reading="おはよう、ございます。"), seconds=2.1)
        pickup = server.tool("submit", parent_job_id=job, request_id="pickup", items=[changed])
        assert pickup["mode"] == "serial" and pickup["parent_job_id"] == job
        assert list(server.follow(pickup["job_id"]))[-1]["ready"] == 1
        choices = [dict(job_id=pickup["job_id"], line_id="0", take_id="B"),
                   dict(job_id=job, line_id="1", take_id="A")]
        selected = cli("picks", "--input", "-", stdin=json.dumps(choices))
        assert [clip["take_id"] for clip in selected] == ["B", "A"]
        assert selected[0]["frames"] == selected[0]["sample_rate"] * 21 // 10
        assert json.loads(Path(selected[0]["metrics"]).read_text())["normalized_text"] == changed["reading"]
        assert path.stat().st_mtime_ns == first
        # One fails inside the tokenizer, another during alias resolution.
        mixed = server.tool("submit", items=[line(20), line(21, reading="▼"), line(22),
                                             line(23, adapter="unknown"), line(24)], mode="pipeline")
        final = list(server.follow(mixed["job_id"]))[-1]
        assert final["state"] == "completed_with_errors" and final["ready"] == 3, final
        log = json.loads(Path(final["manifest"]).read_text())["events"]
        assert [event["line_id"] for event in log if event["state"] == "failed"] == ["21", "23"]
        assert log[1]["error"]["code"] == "invalid_text" and not log[1]["error"]["retryable"]
        assert log[3]["error"]["code"] == "invalid_item"
        check_file(final, log[0])
        check_file(final, log[-1])
        retry = server.tool("submit", retry_of=mixed["job_id"])
        assert retry["total"] == 2 and retry["mode"] == "pipeline"
        result = list(server.follow(retry["job_id"]))[-1]
        retried = json.loads(Path(result["manifest"]).read_text())["events"]
        assert [r["line_id"] for r in retried] == ["21", "23"]
        ordinary = server.call("tools/call", {
            "name": "irodori_batch", "arguments": {"items": [line(1), line(2)], "mode": "serial"},
            "_meta": {"progressToken": "batch"},
        })
        assert ordinary["structuredContent"]["mode"] == "serial"
        assert [n["params"]["progress"] for n in server.notifications
                if n["method"] == "notifications/progress" and n["params"]["progressToken"] == "batch"] == [1, 2]
    print("stdio: snapshot, EOF resume, partial results, retry, pickups and progress passed", flush=True)


@contextlib.contextmanager
def listening(command, socket):
    process = subprocess.Popen([*command, "--listen", socket, "--idle-seconds", "2", "--queue-limit", "2"])
    try:
        end = time.monotonic() + 15
        while not socket.exists():
            if process.poll() is not None or time.monotonic() > end:
                raise RuntimeError("Service did not open a socket")
            time.sleep(0.02)
        assert socket.stat().st_mode & 0o777 == 0o600
        yield process
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise
        assert process.returncode == 0 and not socket.exists(), process.returncode


def task_job(client, key):
    for _ in range(100):
        state = client.call("tasks/get", key)
        if state.get("statusMessage", "").startswith("job_id="):
            return state["statusMessage"].split()[0].split("=")[1]
        time.sleep(0.02)
    raise AssertionError("Missing durable job ID in native task status")


def native_tasks(client, proxy):
    assert client.init["capabilities"]["tasks"]["requests"]["tools"]["call"] == {}
    request = {"name": "irodori_submit", "task": {"ttl": 60000}, "_meta": {"progressToken": "native"},
               "arguments": {"items": [line(10), line(11)]}}
    task = client.call("tools/call", request)["task"]
    result = client.call("tasks/result", {"taskId": task["taskId"]})["structuredContent"]
    assert result["state"] == "completed" and result["ready"] == 2
    progress = [m["params"]["progress"] for m in client.notifications
                if m["method"] == "notifications/progress" and m["params"]["progressToken"] == "native"]
    assert progress and progress[-1] == 2
    request["arguments"]["items"] = [line(i) for i in range(16)]
    task = client.call("tools/call", request)["task"]
    key = {"taskId": task["taskId"]}
    job = task_job(client, key)
    assert client.call("tasks/cancel", key)["status"] == "cancelled"
    last = list(client.follow(job))[-1]
    assert last["state"] == "cancelled" and last["cancelled"] > 0, last
    # Dropping only the native task observer must leave the service job running.
    with Session(proxy) as viewer:
        request["arguments"]["items"] = [line(i) for i in range(5)]
        task = viewer.call("tools/call", request)["task"]
        job = task_job(viewer, {"taskId": task["taskId"]})
    assert list(client.follow(job))[-1]["ready"] == 5


def cancel_while_waiting(client, job):
    client.send("tools/call", {"name": "irodori_status", "arguments": {"job_id": job, "wait_ms": 30000}}, 901)
    client.send("tools/call", {"name": "irodori_cancel", "arguments": {"job_id": job}}, 902)
    responses = {}
    while len(responses) < 2:
        message = client.read()
        if message.get("id") in (901, 902):
            responses[message["id"]] = message["result"]["structuredContent"]
    assert all(r["state"] == "cancelled" and r["cancelled"] == 1 for r in responses.values())


def restore_adapter(client, link, lora):
    items = [line(1), line(2, adapter="late", style="自然に"), line(3)]
    original = client.tool("submit", items=items)
    job = original["job_id"]
    last = list(client.follow(job))[-1]
    events = json.loads(Path(last["manifest"]).read_text())["events"]
    assert [e["state"] for e in events] == ["ready", "failed", "ready"]
    assert events[1]["error"]["code"] == "missing_asset" and events[1]["error"]["retryable"]
    first = check_file(last, events[0])
    saved = first.stat().st_mtime_ns
    link.symlink_to(lora.resolve(), target_is_directory=True)
    retry = client.tool("submit", retry_of=job)
    final = list(client.follow(retry["job_id"]))[-1]
    assert final["ready"] == final["total"] == 1
    take = json.loads((Path(final["directory"]) / "metrics/0000.json").read_text())["take"]
    assert take["line_id"] == "2" and take["effective"]["seed"] == 2
    assert take["effective"]["style"] == "自然に" and first.stat().st_mtime_ns == saved


def shared(command, cli, count, lora):
    # Keep under Darwin's sun_path limit even when the project path is long.
    with tempfile.TemporaryDirectory(prefix="irodori-", dir="/tmp") as tmp:
        sock = Path(tmp) / "server.sock"
        proxy = [command[0], "--connect", sock]
        link = Path(tmp) / "late-adapter"
        if lora:
            command = [*command, "--adapter", f"late={link}"]
        with listening(command, sock):
            with Session(proxy) as a, Session(proxy) as b:
                assert not a.tool("info")["loaded"]
                running = a.tool("submit", items=[line(i) for i in range(24)], request_id="cancel-running")
                current = running["job_id"]
                queued = b.tool("submit", items=[line(25)], request_id="cancel-queued")
                assert queued["job_id"] in a.tool("info")["queued_job_ids"]
                try:
                    a.tool("submit", items=[line(26)])
                except RuntimeError as error:
                    assert "queue full" in str(error)
                else:
                    raise AssertionError("Queue limit ignored")
                cancel_while_waiting(b, queued["job_id"])
                first = next(a.follow(current))
                path = check_file(first, first["events"][0])
                stopped = cli("cancel", "--job-id", current, "--connect", sock)
                assert stopped["state"] == "cancelled" and stopped["ready"] + stopped["cancelled"] == 24
                assert stopped["ready"] and stopped["cancelled"] and path.is_file()
                assert a.tool("cancel", job_id=current) == stopped
                native_tasks(a, proxy)
                if lora:
                    restore_adapter(a, link, lora)
                assert b.tool("info")["loaded"]
                start = time.monotonic()
                long = b.tool("submit", items=[line(i) for i in range(count)], request_id="disconnect")
                job = long["job_id"]
            with Session(proxy) as other:
                first_at = None
                for page in other.follow(job):
                    for event in page["events"]:
                        check_file(page, event)
                        if first_at is None:
                            first_at = time.monotonic() - start
                            assert page["ready"] < count
                elapsed = time.monotonic() - start
                assert page["state"] == "completed" and page["ready"] == count
                print(f"shared: {count} items, first WAV {first_at:.3f}s, finished {elapsed:.3f}s", flush=True)
                assert cli("info", "--connect", sock)["loaded"]
                short = cli("submit", "--connect", sock, "--input", "-", stdin=json.dumps([line(1), line(2)]))
                assert short["state"] in ("queued", "running")
                final = cli("wait", "--job-id", short["job_id"], "--connect", sock, "--format", "json")
                assert final["ready"] == 2
                for _ in range(60):
                    if not other.tool("info")["loaded"]:
                        break
                    time.sleep(0.1)
                else:
                    raise AssertionError("Idle engine was not released")
                assert other.tool("speak", **line(6))["files"][0]["frames"] == int(first["sample_rate"] * 1.5)
    print("shared: concurrency, cancellation, native Tasks, reconnect, CLI and idle reload passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="directory with irodori and irodori-mcp")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--decoder", choices=("standard", "fast"), default="standard")
    parser.add_argument("--count", type=int, default=75)
    parser.add_argument("--lora", type=Path, help="optionally exercise recovery after a missing PEFT asset")
    args = parser.parse_args()
    if not 2 <= args.count <= 4096:
        parser.error("Use --count 2...4096")
    with tempfile.TemporaryDirectory(prefix="irodori-jobs-") as tmp:
        root = Path(tmp)
        speakers = root / "speakers.json"
        speakers.write_text('{"host":{"style":"自然に","version":"1"}}')
        options = ["--models", args.models.resolve(), "--decoder", args.decoder,
                   "--output", root / "out", "--plans", root, "--speakers", speakers]
        command = [args.bin / "irodori-mcp", *options]

        def cli(*args_, stdin=None):
            extra = [] if "--connect" in args_ else options
            result = subprocess.run([args.bin / "irodori", *args_, *extra], text=True, input=stdin,
                                    capture_output=True, timeout=120)
            if result.returncode:
                raise RuntimeError((result.returncode, result.stderr[-500:], result.stdout[:500]))
            return json.loads(result.stdout)

        stdio(command, root, cli)
        shared(command, cli, args.count, args.lora)


if __name__ == "__main__":
    main()
