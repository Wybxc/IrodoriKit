# Connect an agent

The server exposes six local tools through the [official Swift SDK](https://github.com/modelcontextprotocol/swift-sdk). Start with [working local models](GettingStarted.md). Paths returned to the agent are on the same Mac. Configure the service with paths the client can read.

| Tool | Use it for | Result |
|---|---|---|
| `irodori_info` | Check aliases, revisions, asset diagnostics and engine availability | Inventory without loading the weights |
| `irodori_speak` | Audition one [line](Jobs.md#speakers-and-takes) | One WAV in `files` |
| `irodori_batch` | Render 1–32 lines and optionally override `mode` | WAVs in input order |
| `irodori_submit` | Queue a round of up to 4,096 takes | Compact receipt, or a negotiated MCP Task |
| `irodori_status` | Ask for results after a cursor | Counts and a page of events |
| `irodori_cancel` | Stop outstanding work by `job_id` | Latest job summary |

## Direct stdio

Use `command -v irodori-mcp` to find the installed executable. For a client that accepts `mcpServers`, this [configuration](../Examples/mcp.json) uses the standard Apple Silicon Homebrew prefix.

```json
{
  "mcpServers": {
    "irodori": {
      "command": "/opt/homebrew/bin/irodori-mcp"
    }
  }
}
```

After [default setup](GettingStarted.md#prepare-the-default-assets), the server finds the same `~/Library/Application Support/IrodoriKit` data directory as the CLI. For an alternative installation, replace `command` with the full executable path. GUI clients may not inherit your shell environment. If you have custom assets, give the server absolute paths in `args`, for example `["--model", "/path/to/step.safetensors", "--dtype", "fp16", "--codec", "/path/to/codec"]`. See [model selection](Models.md#precision).

The client starts a private `irodori-mcp` process and owns its stdin. Initialize once, send `notifications/initialized`, then discover tools. Reuse the session. The engine loads on first inference or when recovering pending work. End of input shuts down the process, pauses unfinished jobs and releases model memory. Restart with the same output root and bindings to resume.

## Shared service

For multiple clients, repeated CLI launches or jobs that should outlive a client, start a foreground service. Keep the socket path within 103 UTF-8 bytes in a private directory. These commands work from any directory with the default installation.

```sh
SOCKET="$TMPDIR/irodori.sock"
irodori-mcp --listen "$SOCKET" --idle-seconds 300
```

In a second terminal, use the same socket. Copy the `job_id` from the receipt to `JOB`. Use `cancel` in place of `wait` when stopping a job.

```sh
SOCKET="$TMPDIR/irodori.sock"
irodori info --connect "$SOCKET"
printf '%s\n' '{"text":"おはよう。"}' '{"text":"今日はいい天気ですね。"}' |
  irodori submit --connect "$SOCKET" --input - --request-id shared-01
JOB=REPLACE_WITH_JOB_ID
irodori status --connect "$SOCKET" --job-id "$JOB" --limit 8 --wait-ms 5000
irodori wait --connect "$SOCKET" --job-id "$JOB"
```

For MCP use [the shared client configuration](../Examples/mcp-shared.json) with real absolute paths, including the value of `$SOCKET`. To use named plans or speakers, add `--plans DIR` or `--speakers FILE` to the listener. Its `irodori-mcp --connect SOCKET` command forwards stdio frames to the local Unix socket. Each connection negotiates its own protocol session and request IDs. The backend owns one model instance and the job store. Disconnecting a proxy or CLI client leaves durable jobs running. Ctrl-C or SIGTERM on the service closes sessions, pauses the queue and removes its socket. A later launch can reclaim a stale socket owned by the same user. There is no TCP listener, HTTP endpoint, automatic startup or background installer.

The socket is created with mode 0600 and both ends check peer credentials. All clients running under that user are trusted to see job data and cancel work. Use separate output roots and private socket directories for separate projects. Keep personal speaker configs and plan files outside source control.

| Setting | Behavior |
|---|---|
| `--idle-seconds N` | Default 0 keeps a loaded engine until exit. A positive timeout up to 86,400 releases the idle engine and clears the MLX memory cache. The service and job history stay available. The next inference reloads the model. |
| `--queue-limit N` | Default 8, range 1–128, counts the active job plus waiting jobs. Full queues reject new work. A replay of an existing request still succeeds. |
| `--output DIR` | One process owns the job writer lock. Another private stdio session can still use the short tools. Connect to the owner to share jobs, or use a separate directory. |
| `--mode auto` | A standard job with at least two items uses the pipeline. A single item or Fast Decoder uses serial. `serial` and `pipeline` always override auto. |

Set `order` to `adapter` on a job submission to group the same LoRA together in order of first appearance. The CLI equivalent is `--order adapter`. The default is input order.

The queue runs one job at a time. The CPU frontend prepares at most one line ahead while MLX samples the current line and Core ML renders the previous one. Synchronous calls during another synthesis receive a busy response. Use `submit` to queue them. Status, inventory and cancellation remain available.

[Measured startup, reuse, idle memory and response sizes](Sessions.md)

## A typical round

The [tool definitions](../Sources/IrodoriMCP/Tools.swift) share the same item schema. The three short tools retain their existing result shape. `irodori_info` includes aliases, speaker versions, precision, configured mode, decoder, limits, connection type, engine state and queue IDs. `assets.precision` reports the file dtype, and `precision` reports the runtime dtype. The `paths` map from the local CLI stays local. `--out` and `--play` are CLI actions. `irodori_batch` accepts up to 32 items. `irodori_speak` accepts one line.

1. Call `irodori_submit` with exactly one of `items`, `plan` or `retry_of`. The immediate receipt includes `job_id`, total, effective mode, sample rate, output directory and results path. An optional `mode` overrides the service for that round.
2. Call `irodori_status` with the ID, `after: 0`, `limit: 8` and `wait_ms: 5000`. Save `next_cursor` after consuming the page. Default page size is 32, maximum 128. The wait range is 0–30,000 ms. A timeout may yield an empty page.
3. Continue while `has_more` is true or the state is `queued`, `running` or `cancelling`. Terminal results are `completed`, `completed_with_errors`, `failed` or `cancelled`. A `blocked` result needs the original configuration.
4. Call `irodori_cancel` with `job_id` to stop queued or running work. Cancellation is cooperative at inference boundaries. A committed WAV stays available. Repeating cancellation of a finished job leaves it unchanged.

Example arguments for `irodori_submit` with a named speaker, followed by `irodori_status` after the first page.

```json
{"request_id":"scene-2-r1","items":[{"line_id":"3","take_id":"B","speaker":"host","text":"次はAIの話です。","reading":"次はエーアイの話です。","seed":42}]}
```

```json
{"job_id":"REPLACE_WITH_JOB_ID","after":1,"limit":8,"wait_ms":5000}
```

Use `structuredContent` when available. A text block supplies a fallback. Read only completed `ready` files. See [persistence and cursor semantics](Jobs.md#events-and-errors) for retry and recovery rules.

## Progress and native tasks

The [stdio transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and [session lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) use the official Swift SDK. The Unix socket is an optional local extension. For [progress notifications](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/progress), include a progress token in the metadata of a synchronous call or task-augmented submit. Plain submit returns immediately.

Clients negotiating [MCP Tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks) can optionally run `irodori_submit` as a task. On the tested 2025-11-25 protocol this feature is experimental. The task's status message includes `job_id`, its result is a final compact summary, and explicit task cancellation stops the job. The protocol task ID belongs to that session. Save the durable job ID or a stable request ID for reconnection. Clients without task support can use all six tools.

Closing a shared proxy drops the task observer. Work continues in the service. A new client can query the durable job ID. An explicit `tasks/cancel` cancels the associated job. Use `irodori_cancel` directly when no task was negotiated.
