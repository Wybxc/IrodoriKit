# Choose a model in a running MCP session

Pass a `model_id` with the request. The service loads the selected weights when it is ready to render. For a plain line with a working default, call `irodori_speak` directly.

Check for `irodori_register_model` in `tools/list` before passing `model_id`. If it is missing, [upgrade both commands](../CLI/Installation.md#upgrade-from-031) and restart the server. The [0.3.1 server](https://github.com/Wybxc/IrodoriKit/tree/v0.3.1/Docs/MCP) can ignore an unfamiliar argument and use its startup model.

## Find a model

Call `irodori_info` with `{}`. This example shows part of the response while a recording is in progress.

```json
{
  "default_model_id": "studio",
  "models": [
    {"model_id": "studio", "revision": "v5-original", "profile": {"family": 5, "generator": "rf", "sampling_steps": 40}, "precision": "fp16"}
  ],
  "service": {
    "loaded_model_id": "studio",
    "loading_model_id": null,
    "busy": true,
    "queue_limit": 8
  }
}
```

- **Already listed?** Use that ID directly. To check the assets and delivery rules, call `irodori_info` with `{"model_id":"studio"}`.
- **Have a local checkpoint?** Register its path once and keep the returned ID. You can do this while another client is recording.
- **No default?** A service can start with an empty `models` list and `default_model_id: null`. Specify a model on every synthesis request until the operator configures a default at launch.

An operator can [bind names at startup](SharedService.md#register-models). With `--models DIR`, a new `DIR/studio/model.safetensors` can appear during a session. Discovery and registration leave the default unchanged.

It is safe to check the catalog during a training export. A file that is still being written may have an `issue`. Check again once the export finishes. Neither the overview nor `irodori_info` for that folder fixes its file identity. The service pins a discovered name when it accepts a render or job, or recovers a matching pending job. An explicit startup name or a successful path registration already has a binding.

## Register a path

Call `irodori_register_model` with an **absolute path on the server's Mac** to a trusted [v4.1 or v5 Small export](../Models/Compatibility.md#checkpoint-layout). The examples below show tool arguments.

```json
{
  "path": "/Users/me/Voices/experiment/checkpoints/step-12000.safetensors",
  "revision": "step-12000",
  "label": "Narrator audition"
}
```

A directory containing `model.safetensors` works too. The optional `revision` defaults to `local`. Add `label` to recognize the model later without displaying the path. Labels can repeat. Always pass the returned `model_id` to select the checkpoint.

```json
{"path":"/Users/me/Voices/Irodori-TTS-v5-Small"}
```

Registration checks the checkpoint header and required [tokenizer](../Models/CustomModels.md#choose-a-tokenizer) and [decoder](../Models/Setup.md) files. It uses the service's decoder, dtype override and voice aliases. You can start a server with just `irodori-mcp --codec /absolute/path/to/decoder`. Registration never downloads files or loads an engine. Full weight validation happens at first use.

Set `--gpu-decode` **when launching the server**. All registered models share this setting. For example, use `irodori-mcp --codec "$OPT" --gpu-decode 0.40` for an M5 Pro serving PDD2 batches with [optimized graphs](../Models/Setup.md#get-the-standard-decoder). Try `0.30` for M5 Pro MF or PDD4 batches. Leave it at zero for M4 pipelines, RF pipelines, mixed RF workloads or an unmeasured Mac. See the [decoder measurements](../Performance/Decoder.md). Read `service.gpu_decode_fraction` in `irodori_info`. Changing the setting requires a restart and can invalidate unfinished jobs.

The result has the same shape as `irodori_info` for one ID. A new registration is cold. These are selected fields from an example response.

```json
{
  "model_id": "path:a820dcfdac92b50364c1d448",
  "label": "Narrator audition",
  "model_revision": "step-12000",
  "assets": {
    "profile": {
      "family": 5, "generator": "rf", "sampling_steps": 40,
      "capabilities": {
        "caption": false, "voice": true, "style": true, "reference": true,
        "embedding": true, "long_text": true, "max_reference_seconds": 120,
        "continuation": true, "exclusive_inputs": [["voice", "reference", "references", "embedding"]]
      }
    }
  },
  "precision": "fp32",
  "loaded": false,
  "delivery": {"profile": "irodori-v5"}
}
```

## Render or queue a recording

If another client is recording with `studio`, submit your new checkpoint to the same FIFO with `irodori_submit`. Replace the placeholder with the **exact ID returned by registration**.

```json
{
  "model_id": "<returned model_id>",
  "request_id": "scene-3-step-12000-take-1",
  "items": [{"line_id": "3-1", "text": "お待たせしました。"}]
}
```

Save `job_id` and [follow the recording](Workflows.md). If you lose the receipt, repeat the original arguments and `request_id`, even if the checkpoint has since gone offline. The receipt includes the resolved `model_id` and `model_revision` even before the model loads. The current render keeps its engine. Your job loads its checkpoint when it reaches the front of the queue.

When the service is free, use `irodori_speak` for an audition or `irodori_batch` for a short sequence. For example, send this to `irodori_batch`.

```json
{
  "model_id": "studio",
  "items": [
    {"text": "おはようございます。", "seed": 41},
    {"text": "いい天気ですね。", "seed": 42}
  ]
}
```

Set one top-level `model_id` per batch or job. Split a script by checkpoint if its cast needs different base models. Speakers, LoRA adapters and reference audio can vary by line.

## Choose the right delivery rules

For neutral speech, start with plain text. Before directing dialogue or a wordless reaction, read `assets.profile.family` and `delivery` from registration or `irodori_info` **with the target ID**. The overview omits the guides.

| Field in model details | Meaning |
|---|---|
| `model_id` | Opaque selection key to pass back to the service |
| `assets.profile.family` | Recognized architecture, integer `4` or `5` |
| `model_revision` | Revision of the weights, such as `step-12000` |
| `label` | Optional display name. It has no effect on model selection, delivery or replay. |

For `irodori-v4`, follow [v4 captions and emoji](Delivery.md#irodori-tts-v4). For `irodori-v5`, read [the v5 guide](Delivery.md#irodori-tts-v5) at `delivery.guide_url` once per revision. Offline, use `delivery.guide`. Keep scripts, audio and local paths private when opening public documentation. If the profile is absent, check `assets.issue` before using cues. Read `generator` and `sampling_steps` together inside `assets.profile`. RF reports `rf` and 40, PDD reports `pdd` and 4 or 2, and MF reports `meanflow` and 4. A shared v5 delivery profile describes text syntax.

Use `assets.profile.capabilities` to check both explicit and inherited inputs. Omit fields marked false. For each group in `exclusive_inputs`, choose at most one field. On v4, `caption` can accompany a reference. On v5 MF, omit `voice` even in speaker presets. Recheck the profile when switching models. The tool list stays fixed.

## What survives a switch

- **Default and memory.** At most one engine is resident. Omitting `model_id` always selects the configured default. An unknown ID or failed load raises an error. Idle release frees the engine and preserves the registered IDs.
- **Path IDs.** Repeating the same standardized path and revision returns the same ID. A directory and its `model.safetensors` file count as one path. A repeat can show `loaded: true` if a previous render left that model resident. After a restart, register the path again if the ID is absent.
- **Display names.** Reconnect to the same listener to see the same labels. Register the same path and revision with a new nonblank `label` to rename it for all clients. Omit `label` to keep the old one. Labels last for the server process. After a restart, supply them again if needed.
- **Changed files.** Keep the original checkpoint in place for pending jobs. A bound ID cannot be reassigned during a session. Register a replacement with a new path or revision. File identity, size and modification time catch common replacements. Even a byte-identical copy can have a different inode. Matching metadata cannot prove content equality.
- **Missing dependencies.** Use `irodori_info` with the ID to recheck the tokenizer, decoder and voice files. A cached catalog summary describes the checkpoint header only.
- **Recordings.** Jobs keep the choice made at submission. Pending path jobs can recover from the original files on restart. Restore the original names for named jobs. A missing or changed checkpoint can block the affected job while other work continues. A technical retry takes only `retry_of` and an optional new `request_id`. To change models, submit a new job.

[Inventory fields](Reference.md#inventory-fields) · [Shared service](SharedService.md) · [Recording identity](../Reference/RecordingJobs.md#versioning-and-recovery)
