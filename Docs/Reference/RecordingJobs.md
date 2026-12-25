# Recording job contract

A job is one saved round of 1–4,096 takes. Use it when you need incremental files, alternative performances or recovery. For step-by-step examples see [the CLI dialogue](../CLI/Recording.md), [an agent round](../MCP/Workflows.md) or [the Swift service](../Swift/RecordingJobs.md).

## Identify a take

| Identifier | Scope and meaning |
|---|---|
| `job_id` | Service-assigned UUID of a round in one output root |
| `line_id` | Script position. Defaults to `id`, then the zero-based input index as a string |
| `take_id` | Candidate for that position. Defaults to `"A"` |
| `request_id` | Optional caller key used to recognize a repeated submission |
| `parent_job_id` | Existing round associated with a new creative submission |
| `retry_of` | Prior round whose failed work should be retried |

Use **(job_id, line_id, take_id)** to identify a recorded clip. Within one job each line and take pair must be unique. Use explicit, stable line IDs across rounds. `line_id`, `take_id` and a supplied `request_id` must each contain 1–128 UTF-8 bytes. Caller IDs do not determine filenames.

A `Line` holds the [script and reading](SpeechRequests.md), optional speaker and controls. A `Take` pairs the source with its identity, [speaker version](Voices.md#speaker-defaults) and resolved request or per-item error.

## Submit once and reconnect

Provide exactly one input source. Use `items` for lines, `plan` for a named file on the service or `retry_of` for failed work. The service snapshots the source lines and their resolved settings. Editing a plan file cannot change an accepted job.

- Without `request_id` every submission creates another job.
- Within one output root, replay the same `request_id` and input to recover the original job and its current state. This still works when the queue is full or the model, speaker or adapter is unavailable. An accepted retry can be replayed without rechecking the parent’s failed takes.
- A different line, line order, explicitly selected model, parent, retry target, mode, order or analysis setting can produce a conflict. Preserve omitted fields on replay, particularly `model_id` and `mode`. Changing the service default or renaming a model’s display label does not change an accepted request.
- An inline array and a readable named plan with the same lines are equivalent. Editing a line in the file causes a conflict. If the named file is gone, repeat its original name and arguments exactly. A malformed or unsafe file still fails input validation.
- Use a fresh key to generate new audio after changing weights, a voice preset or a default. Replaying an old key only retrieves the existing job. A `blocked` job still needs the original assets to continue.
- Save the returned `job_id`. For known jobs, query their status. A replay receipt can summarize existing results without embedding the events.

The service renders one job at a time in acceptance order. `order: "input"` is the default. `order: "adapter"` groups by adapter in first-seen order while retaining order within each group. The input indices and final manifest keep script order.

## Lifecycle

| State | What the caller can do |
|---|---|
| `queued` | Wait or cancel. A graceful shutdown can return unfinished work here. |
| `running` | Consume completed takes while the rest render. |
| `cancelling` | Keep reading events. Cancellation takes effect at a cooperative boundary. |
| `completed` | All takes are ready. |
| `completed_with_errors` | Keep successful files and inspect individual failures. |
| `failed` | Inspect the job-level error. Some takes can still be ready. |
| `cancelled` | Keep earlier results. Outstanding takes are marked cancelled. |
| `blocked` | Stop polling. The current service cannot resume with these settings. Restore the original bindings and reopen. |

The last five states end a live polling loop once all results have been read. `blocked` describes the current service's view of a preserved job. An offline snapshot can still say `running` after process loss.

## Read progress by cursor

1. Ask for `after: 0` on a new job or restart from your last saved cursor. The page size defaults to 32 (range 1–128). A live query can wait 0–30,000 ms.
2. Process the returned `events` in order. Each `seq` starts at 1 and marks a completion. `index` is the zero-based position in the input, which can differ from completion order.
3. After handling a page, save its `next_cursor`. Use that value for the next `after`. A cursor excludes all previously consumed events. Requesting a position beyond the current log is an error.
4. Continue while `has_more` is true **or** the state is queued, running or cancelling. An empty page can simply be a timeout. Check the job state even if fewer events arrived than expected.

For example, if the second completion is the third input, a page can contain this event.

```json
{"schema_version":1,"seq":2,"index":2,"line_id":"001","take_id":"B","state":"ready","file":"0002.wav","frames":100800}
```

For `ready` join the job's `directory` and the relative `file`. At `sample_rate` 48,000 these 100,800 PCM frames last 2.1 seconds. `failed` events contain an error. `cancelled` events have no new audio. An entire job can fail before every input receives an event.

## Retry or record a pickup

| Situation | Action |
|---|---|
| Lost a receipt | Replay the unchanged submission with the same `request_id`. |
| Process stopped during the round | Resume the same job with its original runtime and assets. |
| A dependency failed and has been restored | Use `retry_of` with the old job ID and a fresh request key. |
| Change the reading, delivery, seed, voice or script | Make a pickup with `parent_job_id`, a new request key and a new take ID at the same line. |

A retry needs a finished job with failures. It creates a new job containing eligible failed entries with their original identifiers, settings and seeds. Previously ready and cancelled entries stay out. Starting with 0.5.0, entries with `retryable: false` also stay out. The service rejects a retry if no work qualifies. A job-level failure can make undelivered entries eligible. Omit new items, plan, parent, mode, order and analysis on retries. A pickup supplies its own lines and speaker choices. The parent ID records lineage and does not copy a cast or edit previous files.

### Errors

Malformed input, incompatible field types, duplicate take identities and submission conflicts can prevent scheduling. A per-take error allows other valid takes to continue. Inspect `error.code`, `message` and `error.retryable`.

The service checks model capabilities after applying speaker defaults. A v5 MeanFlow take with an explicit or inherited voice description gets `invalid_item` and `retryable: false`. Other valid takes can finish. If all takes are invalid, the engine stays unloaded on a cold service. For a pickup, omit the voice description on the line and use `"clear_voice":true` to suppress an inherited description, or select a compatible checkpoint.

| Code | Response |
|---|---|
| `invalid_item`, `invalid_text` | Check reading, alias, length and duration. Submit changed input as a pickup. |
| `invalid_weights` | Check [adapter and weight compatibility](../Models/Compatibility.md). Version any replacement assets. |
| `missing_asset`, `inference` | Restore the missing file or address the runtime problem. Retry failed takes when compatible. |
| `model_load`, `storage` | Inspect the base model or available output storage. Check the latest ready events before retrying. |
| `configuration` | Restore the original settings before resuming a blocked job. |

## Files and manifest

Each job uses `<output>/jobs/<job_id>/`. Consumers can read these files without owning a writer.

| File | Use |
|---|---|
| `results.jsonl` | Incremental events in completion order. Consume only complete newline-terminated records. |
| `manifest.json` | Final status with `events` sorted by input index. Use the supplied `manifest` path when available. |
| `0000.wav`, `metrics/0000.json` | Mono PCM16 and the corresponding source, resolved take, configuration, `normalized_text`, PCM frames, rate and timings. |
| `plan.json` | Read-only input and configuration snapshot for provenance. |

The manifest includes `job_id`, optional request and lineage IDs, `state`, `total`, `ready`, `failed`, `cancelled`, `mode`, `order`, `sample_rate`, paths and any job-level error. Its event entries have the same fields as status events. The `seq` values keep their completion numbers even when the array is sorted. A storage error may prevent finalization.

Use only a ready event to identify a usable file. Keep the full job directory and its output root in place because paths can be absolute. Treat `state.json`, locks, temporary files and key digests as private writer state. Use the status API for live counts. Old jobs are retained until you manage the files yourself.

Starting with 0.5.0, a recognized model's plan, receipt and status include `sampling`, for example `{"strategy":"grouped","limit":2}`. This records the permitted row count for the original job. A serial job or a limit of one means `independent`. A grouped job can still render individual rows. A restart skips committed takes, so a fixed seed can give different results for remaining takes. For neighbour-independent sampling, set `--micro-batch 1` before submission. See [scheduling](../Internals/Scheduling.md#what-survives-a-restart).

Each clip's `metrics.sampling` records the candidate group size (`requested_rows`), rows actually sampled together (`actual_rows`), DiT calls (`forward_calls`) and peak number of branches including the full condition (`peak_branches`). Counts describe the successful call and exclude failed attempts. Members of one group share the counts. To estimate batching coverage, count clips with `actual_rows > 1`. Older files can omit sampling fields.

With `analyze: true`, the metrics file adds `analysis.quiet_ranges` and `analysis.characters_per_second`. Quiet ranges use 10 ms windows below −40 dBFS for at least 150 ms. `start_frame` is inclusive and `end_frame` exclusive. The rate counts normalized characters excluding tags, punctuation and whitespace over the complete clip. These are editing hints without speech recognition or word alignment.

## Select clips across rounds

Pick one ready take per `line_id` in the desired output order. `irodori picks` and Swift `resolvePicks` return paths and timing without copying audio. Use each file's frame count and sample rate, especially when mixing decoders. [Example selection](../CLI/Recording.md#choose-the-final-clips).

## Versioning and recovery

Current records use `schema_version: 1`. Allow additional fields within a supported schema. Readers accept the original unversioned format. Earlier jobs lack a separate input digest. Replays compare the original saved lines and available selections, so an old named script must still be readable or be supplied inline. A resumed legacy job can have both unversioned and versioned events. An unknown version produces an error.

The service resolves the model when it accepts a job. New receipts, status responses and final manifests include `model_id` and `model_revision`. A different ID changes the request key even if two names refer to the same file. Set `model_id` once for the recording round. `retry_of` preserves the original target. Use a new job for a different model.

The plan stores `configuration.model_id`, `configuration.model_revision` and the recognized `configuration.model_version`. When the checkpoint is present, `checkpoint_stamp` records lightweight file metadata for dispatch and recovery. A job created from a [registered path](../MCP/Models.md#register-a-path) also stores an absolute `model_path` locally in `plan.json` so a restart can recover the binding. Keep this file private. A named job requires its original name and binding. Legacy jobs without an ID need one unambiguous match. A blocked job does not prevent other compatible work from running.

The plan records runtime precision in `precision` and storage type in `storage_precision` when known. For an official decoder, a matching verified version and graph fingerprint survive relocation. An unpackaged decoder keeps its path and revision label. The plan also records model, tokenizer, decoder, applicable encoder and runtime revision labels, relevant bindings and available voice file digests. [Label custom assets](../Models/CustomModels.md#label-custom-assets-for-jobs) and keep them unchanged while the service runs. A changed checkpoint file, binding, recorded digest or runtime can prevent resumption. Even a byte-identical replacement can change file identity. Matching metadata cannot prove byte equality. Restore the original files before restarting a blocked job. Older jobs lack some checks. The service can report a missing revision label from a readable saved plan without rewriting completed manifests.

Finish pending jobs with the original runtime before an upgrade. For example, 0.4.0 can read completed 0.3.1 recordings, but it cannot render the missing takes of a 0.3.1 job. Restore the original settings to resume missing work. Keep a backup of the full output root before moving between versions. Completed clips remain readable. [Storage implementation](../Internals/JobPersistence.md) · [Documentation](../README.md)
