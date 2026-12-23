# Recording jobs

Use `speak` for one audition and `batch` for a short synchronous result. Use a job for a whole round, for pickup takes, or when another program should start consuming WAVs before the round ends. Both front ends share the Swift queue, scheduler, snapshot format and atomic writer.

## A first round without a server

With a [Homebrew or archive installation](GettingStarted.md), start from any writable directory and pipe two takes to the CLI.

```sh
printf '%s\n' '{"line_id":"1","take_id":"A","text":"ただいま。","seed":1}' \
  '{"line_id":"1","take_id":"B","text":"ただいま。","seed":2}' |
  irodori run --input - --request-id first-round --output artifacts
```

For a multi-speaker example, run the following from the repository root. [The sample](../Examples/round.jsonl) uses two speakers and two different takes of the first line. It works without personal recordings or adapters.

```sh
irodori run --speakers Examples/speakers.json --input Examples/round.jsonl \
    --request-id demo-01 --analyze true --output artifacts
```

The CLI writes one JSON object per line. The first record contains `type: "submitted"`, `job_id` and the receipt in `job`. Each `type: "event"` record contains `job_id` and one `event`. The final `type: "summary"` record contains the counts and manifest path in `job`. Select `--format json` to print just the summary. A completed run returns exit status 0. A partial, failed, cancelled or blocked final state returns 2. Command errors return 1.

`--input` accepts a JSON array or one JSON object per line. Use `--input -` for stdin. For server-side plan lookup, register a directory with `--plans DIR` and send `--plan round.jsonl` or MCP `{"plan":"round.jsonl"}`. Only relative regular JSON or JSONL files under that directory are accepted. Symlinks, parent traversal, absolute paths and plan files over 8 MiB are rejected. A submission accepts 1–4,096 items.

To inspect one page without starting inference or resume locally after interruption, substitute the job ID printed above.

```sh
irodori status --job-id "$JOB" --after 0 --limit 8 --output artifacts
irodori resume --job-id "$JOB" --speakers Examples/speakers.json --output artifacts
```

Local `status` reads the last saved state and committed rows. After a hard kill it can still show `running`. Only a live service can confirm liveness or long-poll. `resume` schedules the named job only. Pass `--after N` to skip printing events already consumed. Replaying a page never renders audio.

For a long-running queue, see [shared service setup](MCP.md#shared-service). A service has one writer, one active job and a FIFO queue. `--order adapter` groups takes by adapter in order of first appearance, keeping each group stable. It never changes the script indices or manifest order.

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

## Versioning and recovery

Each new `plan.json`, `state.json`, `manifest.json`, `metrics/*.json` and complete row of `results.jsonl` carries `schema_version: 1`. Readers accept the original unversioned format, including its original idempotency keys. A resumed old job can have both unversioned and versioned events. Existing rows are never rewritten. Unknown versions cause a read error. Use the creating release or a compatible newer release to read them. Back up complete job directories before changing versions.

- The plan fixes the source line, effective `SpeechRequest`, role version, seed, mode, order and analysis flag. The configuration records runtime precision in `precision` and the observed checkpoint dtype in `storage_precision` when available. It also includes the model revision, decoder type, a digest of the relevant alias bindings and revisions for the runtime, tokenizer, decoder and any reference encoder.
- The first use of a registered adapter or recording in a job records the SHA-256 of its available files. A service reuses digests while file identity and change time stay the same. Missing files can be restored for retry. Model and codec weights use revision labels. No asset bytes are copied to the plan.
- For an upgrade, finish pending jobs on the original runtime. To read existing jobs from a former working directory, point `--output` at its `artifacts/` folder. See [existing installations](GettingStarted.md#existing-installations).
- Keep assets unchanged while the service runs. Set [custom version labels](Models.md#reuse-and-identity) before submitting work. On recovery, a changed recorded binding, revision or voice digest yields `blocked`. Restore the original settings and restart. To adopt a different voice or revision, submit new takes with a new key.
- Unversioned jobs have only their original path, role, precision and model revision checks. A file replacement at the same location may go undetected for these jobs.

| State | Transition |
|---|---|
| `queued` | Accepted. Starts as `running`, or can be cancelled before starting |
| `running` | Finishes successfully, with per-item failures, or with a job-level error. A graceful shutdown requeues unfinished work |
| `cancelling` | Stops at a cooperative boundary. Uncommitted items receive cancelled events |
| `completed`, `completed_with_errors`, `failed`, `cancelled` | Terminal. Retries create a separate job |
| `blocked` | A service's view of a pending job whose configuration no longer matches. The original checkpoint is preserved |

## Events and errors

Start at `after=0` and use the returned `next_cursor` for the next page. The cursor counts committed journal rows. `after` excludes previously consumed rows. Continue while `has_more` is true or the job is still queued, running or cancelling. An empty long-poll response can be a timeout. A summary with no events may still have unread rows. A job-level failure can leave fewer events than inputs.

An event's `seq` is the completion cursor, starting at 1. Its `index` is the zero-based input position. Always advance using `next_cursor` because adapter grouping can deliver a higher index first. The status page carries one shared `sample_rate`. Combine `directory` with the relative `file` of a ready event.

```json
{"schema_version":1,"seq":2,"index":2,"line_id":"001","take_id":"B","state":"ready","file":"0002.wav","frames":100800}
```

A failed item has a code, message and `retryable` hint. Other items continue. Invalid JSON, wrong field types and duplicate identities fail before scheduling. For the shortest response, read just new events or consume `results.jsonl` locally.

| Error | Handling |
|---|---|
| `invalid_item`, `invalid_text` | Check the line, reading, alias or duration. Use a new pickup for changed inputs. |
| `invalid_weights` | Check adapter compatibility and version the corrected profile. |
| `missing_asset`, `inference` | Restore any missing registered files or clear the runtime problem, then retry failed items. |
| `model_load`, `storage` | Job-level failure. Restore the model or output directory. Previously committed audio stays available. |
| `configuration` | Reopen a blocked job with its original settings. |

## On disk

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

Read the journal for incremental output and the manifest for final script order. Plan and per-clip metadata are read-only provenance. Treat the checkpoint, lock, request digest and any temporary files as private writer state. Ignore additional fields within a supported schema. Keep the original output root in place because summaries contain absolute paths. The relative `file` on each ready event is resolved against its job directory.

## Choosing takes for editing

Keep ASR, timing adjustments, subtitles and editorial decisions outside inference. Store an ordered array in `picks.json`, with one entry per selected line. A pickup replaces only its own selection.

```json
[
  {"job_id":"<pickup job UUID>","line_id":"001","take_id":"C"},
  {"job_id":"<first job UUID>","line_id":"002","take_id":"A"}
]
```

```sh
irodori picks --input picks.json --output artifacts > selected.json
```

The result lists WAV and metrics paths, source indices, frames, sample rates and durations in the selected order. This offline read leaves every take in place. Use exact frames for positioning, including when jobs have different sample rates.
