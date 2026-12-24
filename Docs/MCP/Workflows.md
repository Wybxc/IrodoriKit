# Run a voice session with an agent

Use these as tool **arguments**. Your client supplies the MCP envelope. For a first connection see [client setup](GettingStarted.md). Check `service.speakers`, `service.adapters`, `service.references` and the queue in `irodori_info({})` before referring to a cast or a voice.

## Choose a tool

| Intent | Tool | What to preserve |
|---|---|---|
| Find models, speakers or queue state | `irodori_info` | Overview with `{}`. Pass `model_id` for target assets and delivery guidance. |
| [Register a local path](Models.md#register-a-path), even while busy | `irodori_register_model` | Returned `model_id`, `model_revision` and `delivery` |
| Audition one line now | `irodori_speak` | `files[0].path` and duration |
| Get a few clips in a single response | `irodori_batch` | The ordered `files` array, up to 32 lines |
| Record takes, keep partial work or queue behind active work | `irodori_submit` | The exact submitted input, `request_id` and returned `job_id` |
| Reconnect or collect more takes | `irodori_status` | Latest processed `next_cursor` per job |
| Stop outstanding work | `irodori_cancel` | Ready clips and the final state |

For a particular checkpoint, [choose the target](Models.md) and include its `model_id` at the top of each synthesis call below. Calls without an ID use the configured default. Keep the same model for comparable auditions. For expressive speech or vocal sounds, read that target's `delivery.guide_url` once per revision, or use `delivery.guide` offline.

If the user wants another performance, try a [new direction](Delivery.md#which-controls-can-i-use) or seed. See how to [compare two readings](Delivery.md#compare-two-performances), [slow a rushed ending](Delivery.md#fix-a-rushed-ending) or [make a wordless reaction](Delivery.md#generate-non-speech-vocal-sounds). A job is useful even for one line when a lost response or a later edit matters.

## Audition before recording

For `irodori_speak`, pass one line directly. No cast is required.

```json
{"text":"次はAIの話です。","reading":"次はエーアイの話です。","style":"自然に","seed":41}
```

For `irodori_batch`, wrap a small set of lines in `items`.

```json
{"items":[
  {"id":"greeting","text":"おはようございます。","voice":"明るい女性の声。","seed":42},
  {"id":"reply","text":"今日はどこへ行きましょうか？","style":"落ち着いて","seed":43}
]}
```

When the engine is busy, switch to a queued submission if the user wants a recording. Avoid repeatedly sending short calls while another round is running.

## Record a host and a guest

For this example, the person configuring the server registers [speakers.json](../../Examples/speakers.json) with `--speakers /absolute/path/to/speakers.json`. Verify `host` and `guest` in `service.speakers` from `irodori_info({})`. If the named cast is unavailable, use explicit [voice fields](../Reference/Voices.md) or obtain the right cast before submitting.

Send `irodori_submit` the same [three takes](../../Examples/round.jsonl) as the [CLI dialogue](../CLI/Recording.md). Choose a new request key for a new project.

```json
{
  "request_id":"intro-round-01",
  "analyze":true,
  "items":[
    {"line_id":"001","take_id":"A","speaker":"host","text":"次はAIの話です。","reading":"次はエーアイの話です。","seed":41},
    {"line_id":"002","take_id":"A","speaker":"guest","text":"どんな話ですか？","seconds":1.8},
    {"line_id":"001","take_id":"B","speaker":"host","text":"次はAIの話です。","reading":"次は、エーアイの話です。","style":"少し早口で","seconds":2.1,"seed":43}
  ]
}
```

Save the returned `job_id`. A receipt means the work was accepted. If delivery of the receipt was interrupted, resubmit the **same** arguments and key before trying to register a missing model again. This retrieves the existing job even after a checkpoint has moved. A `blocked` receipt means the original assets must be restored for recording to continue. If the ID is known, call status directly. Use `order: "adapter"` for offline work when grouping voices would help.

## Watch for finished clips

Replace `JOB_ID` with the receipt's value. Call `irodori_status`.

```json
{"job_id":"JOB_ID","after":0,"limit":8,"wait_ms":5000}
```

For each ready event, report the `line_id`, `take_id` and local WAV path built from `directory` and `file`. After delivering a page, persist `next_cursor` and pass it as `after`. Drain remaining pages even if the state is already terminal. [Cursor rules](../Reference/RecordingJobs.md#read-progress-by-cursor) cover timeouts and completion order.

If the user asks to stop, call `irodori_cancel` with `{"job_id":"JOB_ID"}`. Follow the same status loop to collect any results that were already delivered.

## Choose between recovery and a new performance

**Technical retry.** After a failed dependency has been restored, send `irodori_submit` the failed job ID. Check the failed events first. In 0.5.0, `retry_of` skips failures with `retryable: false`. Correct those lines in a pickup.

```json
{"retry_of":"FAILED_JOB_ID","request_id":"intro-retry-01"}
```

**Creative pickup.** Keep the host's script position, request slower delivery and preserve the guest's existing line. Submit a separate candidate with `irodori_submit`.

```json
{
  "parent_job_id":"JOB_ID",
  "request_id":"intro-pickup-01",
  "items":[{"line_id":"001","take_id":"C","speaker":"host","text":"次はAIの話です。","reading":"次は、エーアイの話です。","style":"ゆっくりと。","seed":44}]
}
```

Save its new job ID and start a separate cursor at zero. A plan conflict means the original request key already refers to different inputs. [Recovery and pickup rules](../Reference/RecordingJobs.md#retry-or-record-a-pickup) explain which inputs can change.

## Hand off the edit

Choose one ready performance for each line. For this round, the handoff could contain line 001 take C from the pickup and line 002 take A from the first round. Give the next local tool an ordered list of WAV paths with `frames` and `sample_rate`. Include the three identifiers for each selection so it can be reconstructed.

For an editor on another machine, the paths alone will not move the files. Arrange any transfer with the user. For an on-device edit, [resolve the picks](../CLI/Recording.md#choose-the-final-clips) with the CLI or Swift. There is no separate MCP picks tool.

[Keep a service warm](SharedService.md) · [Tool reference](Reference.md) · [Recording contract](../Reference/RecordingJobs.md)
