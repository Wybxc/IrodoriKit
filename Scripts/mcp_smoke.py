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
    tools = {t["name"]: t for t in send("tools/list", {}, 2)["tools"]}
    assert {"irodori_info", "irodori_speak", "irodori_batch"} <= tools.keys()
    schema = tools["irodori_batch"]["inputSchema"]
    assert schema["required"] == ["items"]
    assert set(schema["properties"]["mode"]["enum"]) == {"auto", "serial", "pipeline"}
    info = send("tools/call", {"name": "irodori_info", "arguments": {}}, 3)["structuredContent"]
    print(info, flush=True)
    default = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "auto"
    assert info["mode"] == default
    single = "serial" if default == "auto" else default
    automatic = "pipeline" if info["decoder"] == "standard" else "serial"
    batch = automatic if default == "auto" else default
    override = "pipeline" if batch == "serial" else "serial"
    item = {"text": "こんにちは。", "seconds": 1.5, "seed": 7}
    if info["adapters"]:
        item["adapter"] = info["adapters"][0]
    items = [item, {"text": "また明日。"}]
    calls = [
        ("irodori_speak", item, single),
        ("irodori_batch", {"items": [item]}, single),
        ("irodori_batch", {"items": items, "mode": override}, override),
        ("irodori_batch", {"items": items}, batch),
        ("irodori_batch", {"items": items, "mode": "auto"}, automatic),
    ]
    for i, (tool, args, expected) in enumerate(calls, start=4):
        result = send("tools/call", {"name": tool, "arguments": args}, i)
        if result.get("isError"):
            raise RuntimeError(result["content"])
        manifest = result["structuredContent"]
        assert manifest["mode"] == expected, (tool, manifest["mode"], expected)
        files = manifest["files"]
        assert [f["index"] for f in files] == list(range(len(args.get("items", [item]))))
        for entry in files:
            with open(entry["path"], "rb") as f:
                assert f.read(4) == b"RIFF"
        print(tool, manifest["mode"], [entry["seconds"] for entry in files], flush=True)
    proc.stdin.close()
    proc.wait(timeout=15)
    assert proc.returncode == 0
    # Frameworks may flush buffered diagnostics only when the process exits.
    for line in proc.stdout:
        assert json.loads(line).get("jsonrpc") == "2.0"
