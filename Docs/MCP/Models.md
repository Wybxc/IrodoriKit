# Use a local model in a running MCP session

The development build has seven tools. Check for `irodori_load_model` in `tools/list` before sending a model ID. If it is missing, [build the current commands](../CLI/Installation.md#multi-model-preview) and restart the server. The [0.3.1 server](https://github.com/Wybxc/IrodoriKit/tree/v0.3.1/Docs/MCP) can ignore an unfamiliar argument and synthesize with its startup model.

For a normal request with a working default, go straight to `irodori_speak`. To choose a checkpoint, call `irodori_info` with `{}`. Look at `model_ids` and `default_model_id`. Each example below is the arguments object for one tool.

## Load a path

You can start the server with just a decoder. If no generators are installed, the initial inventory has empty `model_ids` and no default. Loading a path adds an ID without making it the default.

```sh
irodori-mcp --codec /absolute/path/to/decoder
```

Call `irodori_load_model` with an **absolute path on the server's Mac**. Use a trusted [v5 Small RF export](../Models/Compatibility.md#checkpoint-layout). No startup registration is needed.

```json
{"path":"/Users/me/Voices/experiment/checkpoints/step-12000.safetensors","model_revision":"step-12000"}
```

A directory containing `model.safetensors` works too.

```json
{"path":"/Users/me/Voices/Irodori-TTS-v5-Small"}
```

The optional `model_revision` is a local label. The service uses the checkpoint's [tokenizer](../Models/CustomModels.md#choose-a-tokenizer) unless configured otherwise. The decoder, runtime dtype override, LoRA and reference aliases belong to the service. Prepare the [decoder](../Models/Setup.md) once or set `--codec` when launching the server. This call never downloads files.

A successful call returns an inventory with `loaded: true`. Copy its **exact** `model_id` into `irodori_speak`, replacing the placeholder below.

```json
{"model_id":"<returned model_id>","text":"お待たせしました。"}
```

Set one top-level `model_id` for an entire `irodori_batch` or `irodori_submit`. Separate calls can choose different models. Check the ID in the result or job receipt.

## Use a registered name

If `studio` is listed, call `irodori_info` with the following arguments to check its assets and delivery rules without loading weights.

```json
{"model_id":"studio"}
```

Pass that object to `irodori_load_model` to warm the engine before recording, or simply include `"model_id":"studio"` in the next synthesis. A cold model loads on demand. For example, send this to `irodori_batch`.

```json
{
  "model_id":"studio",
  "items":[
    {"text":"おはようございます。","seed":41},
    {"text":"いい天気ですね。","seed":42}
  ]
}
```

An operator can [register names](SharedService.md#register-models) at launch. A service with `--models DIR` can also discover a newly added `DIR/studio/model.safetensors` during the session. If there is no default, choose an ID for each request.

## Choose the right delivery rules

For neutral speech, start with plain text. Before directing a performance or requesting a wordless sound, inspect the **target** using `irodori_info` or the load result. A v5 result includes these fields.

```json
{
  "model_version":"5",
  "delivery":{
    "profile":"irodori-v5",
    "guide_url":"https://github.com/Wybxc/IrodoriKit/blob/main/Docs/MCP/Delivery.md#irodori-tts-v5"
  }
}
```

Read [the guide](Delivery.md#irodori-tts-v5) once for that model and revision when available. Offline, use `delivery.guide` in the result. Keep the script, audio and local paths private when opening the public documentation. Only v5 Small RF is supported. If the profile is absent, check the target and `assets.issue` before using any control syntax.

## What survives a switch

- **Default.** A warmup never changes it. An unknown ID or failed load returns an error. The service never substitutes another checkpoint.
- **Memory.** One engine can be resident. Concurrent warmups of the same target share the load. A competing warmup gets a busy error during rendering. A [recording job](Workflows.md) can queue behind that work. Idle release frees the engine and preserves the IDs.
- **Paths.** A path ID is derived from the standardized local path and revision label. A directory and its `model.safetensors` file give the same ID. Treat it as opaque. After a restart, load that path again if its ID is absent. Use a new path or revision for changed weights. Keep files unchanged while a job uses them.
- **Recordings.** Each job saves its resolved model. Pending path jobs can recover on restart from the original files. Restore the same names for named jobs. A technical retry takes only `retry_of` and an optional new `request_id`. Switching models for a pickup needs a new submission.

[Inventory fields](Reference.md#inventory-fields) · [Shared service](SharedService.md) · [Recording identity](../Reference/RecordingJobs.md#versioning-and-recovery)
