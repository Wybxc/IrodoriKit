# Recording jobs and local sessions

Use `speak` for one audition and `batch` for a short synchronous result. Use a job for a whole round, for pickup takes, or when another program should start consuming WAVs before the round ends. Both front ends share the Swift queue, scheduler, snapshot format and atomic writer.

## A first round without a server

Run from the repository root with the [local models and executables](../README.md#local-assets) prepared. [The sample](../Examples/round.jsonl) uses two speakers and two different takes of the first line. It works without personal recordings or adapters.

```sh
BIN=.build/xcode/Build/Products/Release
"$BIN/irodori" run --speakers Examples/speakers.json --input Examples/round.jsonl \
    --request-id demo-01 --analyze true --output artifacts
```

The CLI writes one JSON object per line. The first record contains `type: "submitted"`, `job_id` and the receipt in `job`. Each `type: "event"` record contains `job_id` and one `event`. The final `type: "summary"` record contains the counts and manifest path in `job`. Select `--format json` to print just the summary. A completed run returns exit status 0. A partial, failed, cancelled or blocked final state returns 2. Command errors return 1.

`--input` accepts a JSON array or one JSON object per line. Use `--input -` for stdin. For server-side plan lookup, register a directory with `--plans DIR` and send `--plan round.jsonl` or MCP `{"plan":"round.jsonl"}`. Only relative regular JSON or JSONL files under that directory are accepted. Symlinks, parent traversal, absolute paths and plan files over 8 MiB are rejected. A submission accepts 1–4,096 items.

To inspect one page without starting inference or resume locally after interruption, substitute the job ID printed above.

```sh
"$BIN/irodori" status --job-id "$JOB" --after 0 --limit 8 --output artifacts
"$BIN/irodori" resume --job-id "$JOB" --speakers Examples/speakers.json --output artifacts
```

Local `status` reads the last saved state and committed rows. After a hard kill it can still show `running`. Only a live service can confirm liveness or long-poll. `resume` schedules the named job only. Pass `--after N` to skip printing events already consumed. Replaying a page never renders audio.

## One engine for multiple clients

See [connection latency and memory measurements](Sessions.md) for a comparison on M5 Pro. For a single long-lived MCP client, [direct stdio](../Examples/mcp.json) is sufficient. The client launches `irodori-mcp` and owns that process. The first inference loads the engine. Subsequent calls in the session reuse it. Closing stdin ends the private process, pauses unfinished jobs and releases model memory. Restart with the same output and settings to resume matching jobs.

For repeated CLI calls, multiple MCP clients or work that must outlive a client, start one foreground service. Use a short path in a private directory. Darwin allows up to 103 UTF-8 bytes for the socket path.

```sh
SOCKET="$TMPDIR/irodori.sock"
"$BIN/irodori-mcp" --listen "$SOCKET" --models models --output artifacts \
    --plans Examples --speakers Examples/speakers.json --idle-seconds 300
```

In another terminal set `BIN` and `SOCKET` to the same values.

```sh
"$BIN/irodori" info --connect "$SOCKET"
"$BIN/irodori" submit --connect "$SOCKET" --plan round.jsonl --request-id shared-01
"$BIN/irodori" status --connect "$SOCKET" --job-id "$JOB" --limit 8 --wait-ms 5000
"$BIN/irodori" wait --connect "$SOCKET" --job-id "$JOB" --after 0
"$BIN/irodori" cancel --connect "$SOCKET" --job-id "$JOB"
```

For MCP use [the shared client configuration](../Examples/mcp-shared.json) with real absolute paths. Its `irodori-mcp --connect SOCKET` command forwards stdio frames to the local Unix socket. Each connection negotiates its own protocol session and request IDs. The backend owns one model instance and the job store. Disconnecting a proxy or CLI client leaves durable jobs running. Ctrl-C or SIGTERM on the service closes sessions, pauses the queue and removes its socket. A later launch can reclaim a stale socket owned by the same user. There is no TCP listener, HTTP endpoint, automatic startup or background installer.

The socket is created with mode 0600 and both ends check peer credentials. All clients running under that user are trusted to see job data and cancel work. Use separate output roots and private socket directories for separate projects. Keep personal speaker configs and plan files outside source control.

| Setting | Behavior |
|---|---|
| `--idle-seconds N` | Default 0 keeps a loaded engine until exit. A positive timeout up to 86,400 releases the idle engine and clears the MLX memory cache. The service and job history stay available. The next inference reloads the model. |
| `--queue-limit N` | Default 8, range 1–128, counts the active job plus waiting jobs. Full queues reject new work. A replay of an existing request still succeeds. |
| `--output DIR` | One process owns the job writer lock. Another private stdio session can still use the short tools. Connect to the owner to share jobs, or use a separate directory. |
| `--mode auto` | A standard job with at least two items uses the pipeline. A single item or Fast Decoder uses serial. `serial` and `pipeline` always override auto. |
| `--order input` | Preserve submission order by default. `adapter` groups the same LoRA together in order of first appearance. It can reduce adapter switches. Total time depends on the workload. |

The queue runs one job at a time. The CPU frontend prepares at most one line ahead while MLX samples the current line and Core ML renders the previous one. Synchronous calls during another synthesis receive a busy response. Use `submit` to queue them. Status, inventory and cancellation remain available.

## Speakers and takes

A speaker is a set of defaults in a JSON object loaded at startup. For example, register `--adapter narrator=local/narrator --reference studio=local/studio.wav` with a consented sample, then bind those aliases in `--speakers local/speakers.json`.

```json
{
  "host": {"version":"2", "adapter":"narrator", "reference":"studio", "style":"自然に", "seed":7},
  "guest": {"voice":"明るい声。", "style":"楽しそうに"}
}
```

Use `speaker` for a role and `voice` for a textual voice description. Each line can override defaults including `adapter`, `style`, `seconds` and `seed`. An explicit `voice` replaces an inherited `reference`, and an explicit `reference` replaces an inherited `voice`. Do not specify both on the same line. A speaker's `version` is a string. Omit it to derive a short identifier from the profile. Bump it when changing an asset in place.

| Field | Meaning |
|---|---|
| `text` | Required original script, retained even when the spoken form changes. |
| `reading` | Optional spoken form, sent through the normal v5 frontend. The metrics file retains the normalized text actually tokenized. |
| `line_id` | Script position as a string. Defaults to the legacy `id`, then the zero-based index as a string. Set it explicitly for pickups. |
| `take_id` | Candidate at this position, default `"A"`. Each pair of `line_id` and `take_id` must be unique within one job. |
| `id` | Optional legacy tag. Like all caller-supplied identifiers, it never becomes a filename. |
| `seed`, `seconds` | Seed defaults to 0. Leave seconds unset for predicted duration, or supply 0.5–60 seconds. |

The stable key for an artifact is `(job_id, line_id, take_id)`. Use a fresh `request_id` and a new `take_id` for a creative change. `parent_job_id` records the earlier round. For example, submit one pickup through `irodori_submit`.

```json
{
  "request_id":"demo-pickup-01",
  "parent_job_id":"<previous job UUID>",
  "items":[{"line_id":"001","take_id":"C","speaker":"host","text":"次はAIの話です。","reading":"次は、エーアイの話です。","seed":44}]
}
```

Use `{"retry_of":"<job UUID>","request_id":"recovery-01"}` for a technical retry. It takes only failed entries of a terminal job, retaining the original IDs, settings and effective seeds. Cancelled entries stay cancelled. A job-level load failure makes all undelivered entries eligible. Correct invalid input through a pickup. The CLI flags are `--parent-job-id` and `--retry-of`.

The server snapshots the input at submission. Editing a source file cannot change an accepted job. Repeating a `request_id` with the same snapshot returns the original job. A changed plan, mode, revision or role binding returns a conflict. Named plans and equivalent inline arrays share a key. Without a request ID each submit creates a new job.

The fingerprint covers small JSON records, declared revisions and registered locations. It never reads weights or audio to check their contents. The defaults assume the pinned model layout. Pass `--precision` and `--model-revision` for custom assets. Treat model, tokenizer, codec, adapter and reference files as immutable during a run. Restart with a new revision after replacing them in place. Pending jobs whose original bindings do not match report `blocked` until restored. No weights are copied into a snapshot.

## MCP calls and delivery

The [tool definitions](../Sources/IrodoriMCP/Tools.swift) share the same item schema. The three short tools retain their existing result shape. `irodori_info` includes aliases, speaker versions, precision, configured mode, decoder, limits, connection type, engine state and queue IDs. `irodori_batch` accepts up to 32 items. `irodori_speak` accepts one line.

1. Call `irodori_submit` with exactly one of `items`, `plan` or `retry_of`. The immediate receipt includes `job_id`, total, effective mode, sample rate, output directory and results path. An optional `mode` overrides the service for that round.
2. Call `irodori_status` with the ID, `after: 0`, `limit: 8` and `wait_ms: 5000`. Save `next_cursor` after consuming the page. Default page size is 32, maximum 128. The wait range is 0–30,000 ms. A timeout may yield an empty page.
3. Continue while `has_more` is true or the state is `queued`, `running` or `cancelling`. Terminal results are `completed`, `completed_with_errors`, `failed` or `cancelled`. A `blocked` result needs the original configuration.
4. Call `irodori_cancel` with `job_id` to stop queued or running work. Cancellation is cooperative at inference boundaries. A committed WAV stays available. Repeating cancellation of a finished job leaves it unchanged.

An event's `seq` is the completion cursor, starting at 1. Its `index` is the zero-based input position. Always advance using `next_cursor` because adapter grouping can deliver a higher index first. The status page carries one shared `sample_rate`. Combine `directory` with the relative `file` of a ready event.

```json
{"seq":2,"index":2,"line_id":"001","take_id":"B","state":"ready","file":"0002.wav","frames":100800}
```

A failed item has a code, message and `retryable` hint. Other items continue. Invalid JSON, wrong field types and duplicate identities fail before scheduling. For the shortest response, read just new events or consume `results.jsonl` locally.

| Error | Handling |
|---|---|
| `invalid_item`, `invalid_text` | Check the line, reading, alias or duration. Use a new pickup for changed inputs. |
| `invalid_weights` | Check adapter compatibility and version the corrected profile. |
| `missing_asset`, `inference` | Restore any missing registered files or clear the runtime problem, then retry failed items. |
| `model_load`, `storage` | Job-level failure. Restore the model or output directory. Previously committed audio stays available. |
| `configuration` | Reopen a blocked job with its original settings. |

### On disk

Each job lives under `<output>/jobs/<UUID>/`. Its directory has mode 0700.

| File | Contents |
|---|---|
| `plan.json` | Immutable input, role version, effective parameters, model and scheduling snapshot. |
| `state.json` | Lifecycle checkpoint and request identity. Use the CLI or MCP status call for live counts. |
| `results.jsonl` | One newline-terminated event per committed result in completion order. Tail complete lines only. |
| `0000.wav`, `metrics/0000.json` | Mono PCM16 and full input, normalized text, precision, PCM frame count and stage timings. |
| `manifest.json` | Final status and events sorted by original input index. |

WAV and metadata are closed and atomically renamed before the ready event is appended. The log is the commit point. After interruption the writer truncates a partial trailing line, skips committed indices and regenerates only missing work. A WAV without a ready row is uncommitted. Keep these files together and retain any files referenced by edits. The service never deletes old jobs automatically.

`analyze: true` or `--analyze true` adds `quiet_ranges` and `characters_per_second` to each metrics file. Quiet ranges use 10 ms windows below −40 dBFS for at least 150 ms, with inclusive start and exclusive end frames. Rate counts normalized characters excluding tags, whitespace and punctuation over the complete clip. These hints do not perform speech recognition or determine edit points.

### MCP progress and native tasks

The [stdio transport](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and [session lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) use the official Swift SDK. The Unix socket is an optional local extension. For [progress notifications](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/progress), include a progress token in the metadata of a synchronous call or task-augmented submit. Plain submit returns immediately.

Clients negotiating [MCP Tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks) can optionally run `irodori_submit` as a task. On the tested 2025-11-25 protocol this feature is experimental. The task's status message includes `job_id`, its result is a final compact summary, and explicit task cancellation stops the job. The protocol task ID belongs to that session. Save the durable job ID or a stable request ID for reconnection. Clients without task support can use all six tools.

## Choosing takes for editing

Keep ASR, timing adjustments, subtitles and editorial decisions outside inference. Store an ordered array in `picks.json`, with one entry per selected line. A pickup replaces only its own selection.

```json
[
  {"job_id":"<pickup job UUID>","line_id":"001","take_id":"C"},
  {"job_id":"<first job UUID>","line_id":"002","take_id":"A"}
]
```

```sh
"$BIN/irodori" picks --input picks.json --output artifacts > selected.json
```

The result lists WAV and metrics paths, source indices, frames, sample rates and durations in the selected order. This offline read leaves every take in place. Use exact frames for positioning, including when jobs have different sample rates.
