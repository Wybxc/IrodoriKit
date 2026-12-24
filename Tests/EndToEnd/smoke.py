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
    def __init__(self, args, env=None):
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0, env=env)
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


def task(client, **arguments):
    request = {"name": "irodori_submit", "task": {"ttl": 60000}, "arguments": arguments}
    reply = client.call("tools/call", request)
    return {"taskId": reply["task"]["taskId"]}


def installation(cli, root):
    """Exercise the local setup contract without downloading any weights."""
    env = dict(os.environ, IRODORI_HOME=str(root / "data home"))

    snapshot = root / "cache"
    blob = root / "blob"
    blob.write_bytes(b"fixture")
    command = [cli, "prepare", "decoder", "--input", snapshot]
    for graph in ("decoder_stage_0", "decoder-stage1", "decoder_stage_2_2d_fixed_w128",
                  "decoder_stage_2_2d_fixed_w768", "decoder_stage_3_2d_fixed_w1536"):
        for name in ("coremldata.bin", "model.mil", "weights/weight.bin"):
            if "w768" in graph and "weights" in name:
                continue
            file = snapshot / "fp16" / (graph + ".mlmodelc") / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.symlink_to(blob)
    result = json.loads(subprocess.check_output(command, env=env))
    prepared = Path(env["IRODORI_HOME"]) / "assets" / "decoder" / "standard"
    assert Path(result["path"]).samefile(prepared)
    assert not any(path.is_symlink() for path in prepared.rglob("*"))
    wide = Path("decoder_stage_2_2d_fixed_w768.mlmodelc/weights/weight.bin")
    assert (prepared / wide).read_bytes() == blob.read_bytes() and not (snapshot / "fp16" / wide).exists()
    info = json.loads(subprocess.check_output(
        [cli, "info", "--model", f"test={root / 'missing'}", "--model-id", "test"], env=env, cwd=root))
    assert Path(info["paths"]["codec"]).samefile(prepared)
    def status(*flags):
        return json.loads(subprocess.check_output([cli, "info", "--models", root / "other", *flags],
                                                  env=env, cwd=root))["service"]
    assert status()["decoder_source"] == "user"
    invalid = status("--codec", root / "absent")
    assert invalid["decoder_source"] == "explicit" and invalid["decoder_issue"]
    assert all(path.startswith("model/") for path in info["assets"]["missing"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="folder containing irodori and irodori-mcp")
    parser.add_argument("--models", type=Path)
    parser.add_argument("--v4", type=Path, help="optional v4.1 checkpoint alongside the v5 models")
    parser.add_argument("--decoder", choices=["standard", "fast"], default="standard")
    args = parser.parse_args()
    if args.v4 and not args.models:
        parser.error("--v4 requires --models")
    cli, server = (args.bin.resolve() / name for name in ("irodori", "irodori-mcp"))
    examples = Path(__file__).resolve().parents[2] / "Examples"
    # A short, private path fits Darwin's sockaddr_un even for a deep checkout.
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="irodori-") as tmp:
        installation(cli, Path(tmp))
        socket = Path(tmp) / "voice.sock"
        flags = ["--models", (args.models or Path(tmp)).resolve(), "--decoder", args.decoder, "--output", tmp]
        if args.models:
            flags += ["--codec", args.models.resolve() / args.decoder]
        proxy = [server, "--connect", socket]
        with Session([server, "--output", tmp], env=dict(os.environ, IRODORI_HOME=tmp)) as direct:
            assert "delivery.guide_url" in direct.init["instructions"]
            tools = direct.call("tools/list", {})["tools"]
            assert {t["name"] for t in tools} == {"irodori_" + name for name in
                                                 ("info", "register_model", "speak", "batch", "submit", "status", "cancel")}
            info = direct.tool("info")
            assert info["service"]["connection"] == "stdio" and info["service"]["loaded_model_id"] is None
            assert not info["models"] and info["default_model_id"] is None and "delivery" not in info
        flags += ["--speakers", examples / "speakers.json", "--plans", examples]
        with listening([server, *flags], socket), Session(proxy) as client:
            def command(name, *options, expected=0):
                result = subprocess.run([cli, name, "--connect", socket, *options], stdout=subprocess.PIPE, timeout=120)
                assert result.returncode == expected, result.stdout
                return json.loads(result.stdout)

            info = command("info")
            state = info["service"]
            assert state["connection"] == "unix" and state["loaded_model_id"] is None
            assert "tasks" in client.init["capabilities"]
            if args.models:
                assert any(m["model_id"] == "fp16" and m["profile"]["family"] == 5 for m in info["models"])
                checkpoint = args.models.resolve() / "fp16" / "model.safetensors"
                detail = client.tool("register_model", path=str(checkpoint), revision="test", label="Studio 1")
                target = detail["model_id"]
                assert not detail["loaded"] and detail["label"] == "Studio 1"
                assert detail["delivery"]["profile"] == "irodori-v5"
                assert command("register-model", "--path", checkpoint.parent, "--revision", "test",
                               "--label", "Studio 1") == detail
                assert command("info", "--model-id", target) == detail
                if args.v4:
                    legacy = client.tool("register_model", path=str(args.v4.resolve()))
                    assert legacy["delivery"]["profile"] == "irodori-v4"
                    assert legacy["assets"]["profile"]["capabilities"]["caption"]
                    assert command("info", "--model-id", target)["delivery"] == detail["delivery"]
                catalog = client.tool("info")
                assert catalog["service"] == state
                assert any(m["model_id"] == target and m["label"] == "Studio 1" for m in catalog["models"])
                assert client.call("tools/list", {})["tools"] == tools
                if args.v4:
                    sample = client.tool("speak", model_id=legacy["model_id"], text="🤭こんにちは。",
                                         caption="落ち着いた女性。", seconds=1.5)
                    assert sample["model_id"] == legacy["model_id"] and sample["files"][0]["frames"] > 0
                path = Path(tmp) / "test clip.wav"
                result = command("speak", "--model-id", target, "--text", "こんにちは。", "--seconds", "1.5", "--out", path)
                assert result["model_id"] == target and result["model_revision"] == "test"
                clip = result["files"][0]
                assert Path(clip["path"]).samefile(path)
                with wave.open(clip["path"]) as audio:
                    assert audio.getnframes() == clip["frames"] == int(state["sampleRate"] * 1.5)
                if args.v4:
                    assert client.tool("info")["service"]["loaded_model_id"] == target
                    assert client.call("tools/list", {})["tools"] == tools
                items = json.loads((examples / "batch.json").read_text())
                reply = client.call("tools/call", {
                    "name": "irodori_batch", "_meta": {"progressToken": "preview"},
                    "arguments": {"items": items},
                })
                assert reply["structuredContent"]["model_id"] == info["default_model_id"]
                assert [f["id"] for f in reply["structuredContent"]["files"]] == [item["id"] for item in items]
                assert any(m["method"] == "notifications/progress" and
                           m["params"]["progressToken"] == "preview" for m in client.notifications)

                # Native cancellation stops the durable job. Losing a session only drops its observer.
                key = task(client, model_id=target, items=[{"text": "また明日。", "seconds": 1.5}] * 16)
                job = task_job(client, key)
                assert client.call("tasks/cancel", key)["status"] == "cancelled"
                stopped = command("wait", "--job-id", job, "--format", "json", expected=2)
                assert stopped["state"] == "cancelled" and stopped["model_revision"] == "test"
                with Session(proxy) as viewer:
                    job = task_job(viewer, task(viewer, plan="round.jsonl"))
                takes = (examples / "round.jsonl").read_text().splitlines()
                assert command("wait", "--job-id", job, "--format", "json")["ready"] == len(takes)
    print("CLI, stdio and shared socket passed" + (", including audio and native tasks" if args.models else ""))


if __name__ == "__main__":
    main()
