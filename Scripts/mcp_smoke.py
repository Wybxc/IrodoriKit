#!/usr/bin/env python3
"""Drive a real MCP stdio session. Pass the executable followed by its server flags."""
import json
import subprocess
import sys

with subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
    def send(method, params, number=None):
        request = dict(jsonrpc="2.0", method=method, params=params)
        if number is not None:
            request["id"] = number
        print(json.dumps(request), file=proc.stdin, flush=True)
        if number is None:
            return
        for line in proc.stdout:
            response = json.loads(line)
            if response.get("id") == number:
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response["result"]
        raise RuntimeError("Server closed the stream")

    init = send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                              "clientInfo": {"name": "smoke", "version": "1"}}, 1)
    send("notifications/initialized", {})
    print(init["serverInfo"], flush=True)
    names = {t["name"] for t in send("tools/list", {}, 2)["tools"]}
    assert {"irodori_info", "irodori_speak", "irodori_batch"} <= names
    info = send("tools/call", {"name": "irodori_info", "arguments": {}}, 3)["structuredContent"]
    print(info, flush=True)
    item = {"text": "こんにちは。", "seconds": 1.5, "seed": 7}
    if info["adapters"]:
        item["adapter"] = info["adapters"][0]
    for i, (tool, args) in enumerate([("irodori_speak", item),
                                       ("irodori_batch", {"items": [item, {"text": "また明日。"}]})], start=4):
        result = send("tools/call", {"name": tool, "arguments": args}, i)
        if result.get("isError"):
            raise RuntimeError(result["content"])
        files = result["structuredContent"]["files"]
        assert len(files) == i - 3
        for entry in files:
            with open(entry["path"], "rb") as f:
                assert f.read(4) == b"RIFF"
        print(tool, [entry["seconds"] for entry in files], flush=True)
    proc.stdin.close()
    proc.wait(timeout=15)
    assert proc.returncode == 0
    # Frameworks may flush buffered diagnostics only when the process exits.
    for line in proc.stdout:
        assert json.loads(line).get("jsonrpc") == "2.0"
