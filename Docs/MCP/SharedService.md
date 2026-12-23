# Share one local engine

Use a shared service when several MCP clients or repeated Terminal calls should reuse the same model, or when queued jobs need to survive a client disconnect. For a single client that owns the process, [direct stdio](GettingStarted.md) is simpler.

## Start the listener

After [setting up assets](../Models/Setup.md), run this in one terminal. The listener stays in the foreground. The first line sets a short path in the Mac user's temporary directory.

```sh
SOCKET="$TMPDIR/irodori.sock"
printf '%s\n' "$SOCKET"
irodori-mcp --listen "$SOCKET" --idle-seconds 300
```

Keep the printed path. The engine loads for inference and can be released after five idle minutes. The listener and job history remain available. Set the model locations, output root, registered aliases and speaker profiles on this process.

## Connect a second terminal

Use the same socket path. If the terminals have different temporary directories, replace the assignment with the absolute path printed above.

```sh
SOCKET="$TMPDIR/irodori.sock"
irodori info --connect "$SOCKET"
printf '%s\n' '{"text":"おはよう。"}' '{"text":"今日はいい天気ですね。"}' |
  irodori submit --connect "$SOCKET" --input - --request-id shared-01 > receipt.json
JOB="$(plutil -extract job_id raw -o - receipt.json)"
irodori status --connect "$SOCKET" --job-id "$JOB" --limit 8 --wait-ms 5000
irodori wait --connect "$SOCKET" --job-id "$JOB"
```

Look for `connection: "unix"`. The receipt contains the durable job ID. `wait` starts reading at the beginning unless you specify a saved `--after` cursor. To stop unfinished work, use `irodori cancel --connect "$SOCKET" --job-id "$JOB"`.

## Connect MCP clients

Use this [client configuration](../../Examples/mcp-shared.json) with the real executable and socket paths. Use the absolute path, including in GUI clients that do not expand shell variables.

```json
{
  "mcpServers": {
    "irodori": {
      "command": "/opt/homebrew/bin/irodori-mcp",
      "args": ["--connect", "/absolute/short/path/irodori.sock"]
    }
  }
}
```

Each client launches a lightweight stdio proxy. The listener owns one engine and one FIFO queue. Each connection initializes its own MCP session. Closing a proxy or CLI client leaves the listener and accepted jobs running.

## Server options

| Option | Effect |
|---|---|
| `--listen SOCKET` | Accept local clients on this Unix socket. Without it the server uses stdio. |
| `--connect SOCKET` | Proxy only. Pass no other server flags on this invocation. |
| `--idle-seconds N` | 0 keeps the model loaded. Values 1–86,400 permit idle release. The next inference reloads it. |
| `--queue-limit N` | 1–128, default 8. Counts the running job plus queued jobs. |
| `--plans DIR`, `--speakers FILE` | Register named inputs and cast profiles at startup. |
| `--adapter NAME=DIR`, `--reference NAME=FILE` | Register voice assets. Clients select names from `irodori_info`. |
| `--models`, `--output`, `--mode` and [other local options](../CLI/Reference.md#global-options) | Set shared assets, storage and default scheduling. |

Short calls can return a busy error while the service is rendering. Durable submissions can queue. A replay of an accepted request can still find its job when the queue is full.

## Stop or troubleshoot the service

- Use Ctrl-C or SIGTERM on the listener to pause unfinished work, release resources and remove the socket. Restart with the same output root and original configuration to recover pending jobs.
- Use a socket path of at most 103 UTF-8 bytes inside a private directory. If it is in use, connect to the existing service or choose a different path. The listener can reclaim a stale socket it owns.
- A busy job store means another process owns that output root. Connect to its service or choose another `--output` directory. Keep the writer lock intact.
- Use `irodori_info` to check `active_job_id`, `queued_job_ids`, `blocked_job_ids`, `busy` and `loaded`. Restart after changing files or alias bindings.

## Local access

The socket has permissions 0600 and both sides check the peer's effective user ID. Other processes running as the same macOS user can access job data and cancel work through the socket. Protect recordings and speaker files accordingly. No TCP port, HTTP endpoint or login service is created.

[Session measurements](../Performance/Sessions.md) · [Protocol lifecycle](Reference.md#lifecycle) · [Agent workflows](Workflows.md)
