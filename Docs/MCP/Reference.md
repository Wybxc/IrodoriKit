# MCP tool and protocol reference

For connection instructions see [Connect an agent](GettingStarted.md). For example tool arguments see [Agent workflows](Workflows.md). The server uses the [Swift MCP SDK](https://github.com/modelcontextprotocol/swift-sdk). The [tool definitions](../../Sources/IrodoriMCP/Tools.swift) and the running server's `tools/list` provide the input schemas.

Check for `irodori_register_model` in `tools/list` before sending `model_id` to an [older installation](../CLI/Installation.md#upgrade-from-031). [Register a local path](Models.md#register-a-path) or use a listed ID.

The server can sample adjacent compatible RF lines together. To prioritize the first clip or keep a seeded take independent of its neighbours, launch the engine owner with [`--micro-batch 1`](../Internals/Scheduling.md#which-lines-share-a-tensor). Configure this at startup on the private server or shared listener. The tool arguments stay the same.

## Lifecycle

1. Launch `irodori-mcp` on [stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports), or launch a [local proxy](SharedService.md) with `--connect SOCKET`.
2. Follow the [initialization handshake](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle). Read the negotiated capabilities and any `instructions` from `initialize`. Send `notifications/initialized`, then `tools/list`. Initialize each session once.
3. Use `tools/call` with `name` and `arguments`. Reuse the session across calls. Prefer `structuredContent` on success. A text block provides a fallback. File paths refer to the server's Mac.
4. Close stdin to end a session. A private server pauses unfinished jobs and releases the engine. A proxy leaves the listener running. Reconnect using the same output root and bindings, then query the saved job ID. Recovery may already be using the engine.

Model registration, loading, switching and eviction leave `initialize.instructions` and `tools/list` unchanged. No new handshake is needed. The server supplies version-specific [delivery guidance](Delivery.md) in the details for one model.

Here is a complete request after initialization. Other JSON examples in the guides show just the `arguments` object.

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"irodori_info","arguments":{}}}
```

## Synchronous tools

See the [delivery guide](Delivery.md) for expressive dialogue, local pacing and wordless sounds. Its examples are tool arguments.

| Tool | Arguments | Returned data |
|---|---|---|
| `irodori_info` | `{}` or `{"model_id":"studio"}` | Catalog and service state, or details for just the requested model |
| `irodori_register_model` | Required `path`, optional `revision` and `label` | Details for the registered model, including its reusable `model_id` |
| `irodori_speak` | One [line object](../Reference/SpeechRequests.md#field-names-and-limits) with `text` required | One entry in `files` |
| `irodori_batch` | `items` containing 1–32 lines, optional `mode` | [Short result](../Reference/SpeechRequests.md#batches-and-results) with one file per item in input order |

Only `irodori_register_model` accepts a checkpoint `path`. Supply an absolute local directory or `.safetensors` file on the server's Mac. The `revision` defaults to `local`. A nonblank `label` sets the shared display name. Omit it on repeat registration to preserve the name. Registration checks the header and required files, leaves the engine alone and works during inference. Repeating a path and revision reuses its ID. [Register replacements under a new revision](Models.md#what-survives-a-switch).

`irodori_speak`, `irodori_batch` and a new `irodori_submit` accept an optional top-level `model_id`. Omit it to use the configured default, even when another model is resident. A missing default or an unknown ID produces an error. Never put `model_id` inside `items`. Results and receipts include the resolved `model_id` and `model_revision`.

List aliases with `irodori_info` before [selecting recordings or a speaker embedding](../Reference/Voices.md#choose-a-speaker-source). Pass registered aliases only. Ask for [continuation](../Reference/SpeechRequests.md#continue-a-recording) when the next line must follow a specific recording. Send only the new words as `text`. Use [automatic splitting](../Reference/SpeechRequests.md#read-long-text) for a long passage with one final WAV. Use separate items when you need individual takes.

Use `clear_voice: true` to suppress the preset voice source for a line. Omit all four voice source fields in that case.

Pass line fields directly to `irodori_speak`. For example, use `{"text":"また明日。","seconds":1.5}`. Use registered names for `speaker`, `adapter` and `reference`. The only `mode` values are `auto`, `serial` and `pipeline`. Playback and export destinations belong to the caller.

### Inventory fields

Model profiles group the family, sampler, step count and input capabilities. For 0.5.0 see the [tagged reference](https://github.com/Wybxc/IrodoriKit/blob/v0.5.0/Docs/MCP/Reference.md).

**Overview.** `irodori_info({})` always returns three top-level fields. `default_model_id` is a string or `null`. `models` is an array of summaries with `model_id`, optional `label`, `revision`, recognized `profile` and runtime `precision`. A missing or incompatible checkpoint can have an `issue` and omit unknown fields. Listing uses cached headers and never reads the weight tensors. A newly discovered file can change until first use. Global state is under `service`.

| Within `service` | Fields |
|---|---|
| Engine | `loaded_model_id` and `loading_model_id`, each nullable, plus `busy` |
| Work | Optional `active_job_id`, arrays `queued_job_ids` and `blocked_job_ids`, `job_store_busy` |
| Available voices | `adapters`, `references`, `embeddings`, `speakers`, `speaker_versions` |
| Decoder assets | `decoder_source` (bundled, user, explicit), optional `decoder_version`, `decoder_fingerprint`, `decoder_issue` |
| Rendering | `decoder`, `sampleRate`, `mode`, [`gpu_decode_fraction`](Models.md#register-a-path) (server target, 0–1) |
| Limits | `maxBatch`, `max_job_items`, `queue_limit`, `idle_seconds` |
| Connection and capabilities | `connection` (`stdio` or `unix`), `jobs` and `plans`. The last indicates support for named input files. |

**Model details.** `irodori_info({"model_id":"studio"})` and `irodori_register_model` return the following fields for one model. Neither returns the service or other models.

| Field | Meaning |
|---|---|
| `model_id`, `model_revision` | Selection key and weight revision |
| `label` | Optional, non-unique display name shared for the lifetime of this server |
| `assets.profile.family` | Recognized checkpoint family, independent of `serverInfo.version` |
| `loaded` | Whether this specific ID is resident at the time of the call |
| `assets.profile.generator`, `assets.profile.sampling_steps` | Recognized sampler and fixed count. RF uses 40, PDD uses 4 or 2, MeanFlow uses 4 |
| `assets.profile.codec_id` | Required latent format. Compare with `service.codec_id` for compatibility. Standard and Fast both use `dacvae-48khz-v1`. |
| `assets.profile.capabilities` | `caption`, `voice`, `style`, `reference` (single or ordered list), `embedding`, `long_text` and `continuation` indicate runtime support. `max_reference_seconds` limits the combined recordings. A reference also needs an encoder and registered recording. |
| `assets.profile.capabilities.exclusive_inputs` | Supply at most one field from each group, including preset defaults. For v5 RF and PDD this is `[["voice","reference","references","embedding"]]`. |
| `precision`, `assets.precision` | Runtime precision and checkpoint storage precision, respectively |
| `assets.missing`, optional `assets.issue` | Current dependency check and any checkpoint inspection error |
| `delivery` | For recognized models, `profile`, `guide_url` and offline `guide`. See [guide selection](Models.md#choose-the-right-delivery-rules). |

The [local CLI](../CLI/Reference.md#model-selection) can also show a `paths` map. MCP omits it.

## Recording tools

### irodori_submit

Supply exactly one source. The server checks combinations after decoding the tool arguments.

| Source | Type and limits |
|---|---|
| `items` | An array of 1–4,096 line objects |
| `plan` | A relative `.json` or `.jsonl` file under the server's `--plans` directory. Regular files up to 8 MiB, with no symlinks or `..` components. |
| `retry_of` | Job ID for a [technical retry](../Reference/RecordingJobs.md#retry-or-record-a-pickup) |

Use a stable `request_id` (1–128 UTF-8 bytes) for [idempotent submission](../Reference/RecordingJobs.md#submit-once-and-reconnect). For `items` and `plan` you may also pass `model_id`, `parent_job_id` for a pickup, `mode`, `order` (`input` or `adapter`) and `analyze` (boolean). For `retry_of` the only optional argument is `request_id`.

To recover a lost receipt, repeat the original input and `request_id`. Replays can return an existing job even when its model or voice files are missing. A different input under the same key raises a conflict. Use a fresh key to record with changed assets or defaults.

A plain call returns a compact receipt. Check [sampling.strategy and sampling.limit](../Reference/RecordingJobs.md#files-and-manifest) for the job’s grouping policy. Save `job_id`. The receipt contains `model_id`, `model_revision`, `state`, counts, `mode`, `order`, `sample_rate`, `directory` and `results`. Even a replay with ready files can have an empty `events` array.

### irodori_status

| Argument | Type | Default | Range |
|---|---|---|---|
| `job_id` | String | Required | ID from the receipt |
| `after` | Integer | 0 | Through the latest completion |
| `limit` | Integer | 32 | 1–128 |
| `wait_ms` | Integer | 0 | 0–30,000 |

The response adds a page of `events`, `next_cursor` and `has_more` to the job summary. Track `ready`, `failed`, `cancelled` and `total` separately. Start with `after: 0`. Use [cursor rules](../Reference/RecordingJobs.md#read-progress-by-cursor) to drain the job. Consume [files and manifest](../Reference/RecordingJobs.md#files-and-manifest) only when available.

### irodori_cancel

Pass only `job_id`. The response is the latest summary. Follow `irodori_status` if the job is still cancelling. Cancellation preserves earlier completions. Cancelling a finished job leaves it unchanged.

## Progress and MCP Tasks

For [progress notifications](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/progress) on a synchronous synthesis or task-augmented submission, include `_meta.progressToken` in `params` alongside `name` and `arguments`. Plain submissions return immediately. Notifications are transient. Reconnect using the durable job and its cursor.

Only `irodori_submit` supports optional [MCP Tasks](https://modelcontextprotocol.io/specification/2025-11-25/basic/utilities/tasks), experimental in the tested 2025-11-25 protocol. All seven tools work without this extension.

- When negotiated, attach `task` to `params`. Use the returned `task.taskId` as `taskId` with `tasks/get` and `tasks/result`. The status message starts with `job_id=` once the job has been accepted. The result is a compact final summary. Read events via `irodori_status`.
- The protocol task belongs to one session. Closing a shared proxy drops the observer. An explicit `tasks/cancel` asks the service to cancel the corresponding job. A new session can still use `irodori_cancel` with the durable ID.

## Errors

Handle both a JSON-RPC `error` and a tool result with `isError: true`. Inspect its text before using any result fields. An unknown speaker on a short call, for example, returns a tool error. Registration remains available while the engine is busy. Use `irodori_submit` to queue work if capacity remains. For a full queue, wait before retrying an unchanged submission.

A successful protocol response can report a failed job or individual takes with errors. Inspect `state`, `error` and the events. See [job error codes](../Reference/RecordingJobs.md#errors) and [recovery](../Reference/RecordingJobs.md#versioning-and-recovery).

[Agent workflows](Workflows.md) · [Shared service](SharedService.md) · [Documentation](../README.md)
