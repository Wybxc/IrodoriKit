#!/usr/bin/env python3
"""Exercise CLI and MCP transports. Pass --models to include real inference."""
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
            "clientInfo": {"name": "irodori-smoke", "version": "1"},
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


@contextlib.contextmanager
def listening(command, socket):
    process = subprocess.Popen([*command, "--listen", socket])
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


def task(client, count):
    request = {"name": "irodori_submit", "task": {"ttl": 60000},
               "arguments": {"items": [{"text": "また明日。", "seconds": 1.5}] * count}}
    reply = client.call("tools/call", request)
    return {"taskId": reply["task"]["taskId"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="folder containing irodori and irodori-mcp")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--decoder", choices=["standard", "fast"], default="standard")
    args = parser.parse_args()
    cli, server = (args.bin.resolve() / name for name in ("irodori", "irodori-mcp"))
    # A short, private path fits Darwin's sockaddr_un even for a deep checkout.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="irodori-") as tmp:
        socket = Path(tmp) / "voice.sock"
        flags = ["--models", (args.models or Path(tmp)).resolve(), "--decoder", args.decoder, "--output", tmp]
        proxy = [server, "--connect", socket]
        with Session([server, *flags]) as direct:
            tools = direct.call("tools/list", {})["tools"]
            assert {t["name"] for t in tools} == {"irodori_" + name for name in
                                                 ("info", "speak", "batch", "submit", "status", "cancel")}
            assert direct.tool("info")["connection"] == "stdio"
        with listening([server, *flags], socket), Session(proxy) as client:
            def command(name, *options, expected=0):
                result = subprocess.run([cli, name, "--connect", socket, *options], stdout=subprocess.PIPE, timeout=120)
                assert result.returncode == expected, result.stdout
                return json.loads(result.stdout)

            info = command("info")
            assert info["connection"] == "unix" and not info["loaded"]
            assert "tasks" in client.init["capabilities"]
            if args.models:
                clip = command("speak", "--text", "こんにちは。", "--seconds", "1.5")["files"][0]
                with wave.open(clip["path"]) as audio:
                    assert audio.getnframes() == clip["frames"] == int(info["sampleRate"] * 1.5)
                reply = client.call("tools/call", {
                    "name": "irodori_batch", "_meta": {"progressToken": "preview"},
                    "arguments": {"items": [{"text": "おはよう。", "seconds": 1.5}]},
                })
                assert reply["structuredContent"]["files"][0]["frames"] == clip["frames"]
                assert any(m["method"] == "notifications/progress" and
                           m["params"]["progressToken"] == "preview" for m in client.notifications)

                # Native cancellation stops the durable job. Losing a session only drops its observer.
                key = task(client, 16)
                job = task_job(client, key)
                assert client.call("tasks/cancel", key)["status"] == "cancelled"
                assert command("wait", "--job-id", job, "--format", "json", expected=2)["state"] == "cancelled"
                with Session(proxy) as viewer:
                    job = task_job(viewer, task(viewer, 2))
                assert command("wait", "--job-id", job, "--format", "json")["ready"] == 2
    print("CLI, stdio and shared socket passed" + (", including audio and native tasks" if args.models else ""))


if __name__ == "__main__":
    main()
