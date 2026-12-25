# Command-line reference

`irodori COMMAND [OPTIONS]`. Use `irodori --help` for local help. Both commands accept `--version`. Options take one value except `--play` and the help and version switches. Quote paths and arguments that contain spaces.

[First WAV](GettingStarted.md) · [Synthesis guide](Synthesis.md) · [Dialogue walkthrough](Recording.md) · [Install or upgrade](Installation.md)

Upgrading from 0.3.x? [Update model flags and inventory queries](Installation.md#upgrade-from-031) in existing scripts.

## Commands

| Command and required arguments | Result | Where it runs |
|---|---|---|
| `doctor` | Readable diagnostics and resolved paths | Local |
| `info` | List models and service state. Use `--model-id ID` for one model. | Local or connected |
| `register-model --path PATH` | Check a local path and return model details without loading weights | Connected |
| `prepare decoder --input DIR` | Prepared graph folder | Local |
| `prepare encoder --input DIR` | Prepared reference encoder | Local |
| `speak --text TEXT` or `speak --text-file FILE` | One clip | Local or connected |
| `batch --input FILE` | Ordered group of clips | Local or connected |
| `run SOURCE` | Submit a job and follow it | Local or connected |
| `submit SOURCE` | Print the job receipt and disconnect | Connected |
| `status --job-id ID` | One page of status and events | Local snapshot or connected |
| `wait --job-id ID` | Follow an existing job through completion | Connected |
| `resume --job-id ID` | Resume just this job with the original configuration | Local |
| `cancel --job-id ID` | Request a stop and return status | Connected |
| `picks --input FILE` | Resolve selected clips in edit order | Local |

Connected commands take `--connect SOCKET`. The [listener](../MCP/SharedService.md) owns the engine, output, voice aliases and plans. Set the shared defaults at server startup. The connecting CLI reads `--input` and handles `--out` and `--play` on the client. A per-call `--mode` can override scheduling.

## Model selection

- Register a local checkpoint with `--model ID=PATH`. Repeat for more names. A single explicit name becomes the default. For multiple names, select a default with `--default-model ID` or pass a target per request.
- `--models DIR` discovers immediate child directories containing `model.safetensors`. Decoder and encoder paths are independent. It also works alongside named bindings. An explicit name wins over a discovered folder. With no registration flags, the standard models directory is used. With only `--models DIR`, `fp16` is the default if present.
- IDs supplied at startup contain letters, numbers, `-`, `_` or `.`, up to 128 UTF-8 bytes, and cannot start with a dot. Treat IDs returned by path registration as opaque strings.
- Use `--model-id ID` on `info`, `doctor`, `speak`, `batch`, `run` and `submit`. One batch or job uses one target. Omitting the ID on synthesis selects the configured default. An unqualified `info` lists the catalog. A retry always reuses its original target.
- On a [shared service](../MCP/SharedService.md#register-another-checkpoint-from-terminal), `register-model --path PATH` accepts `--revision REV` and `--label NAME`. The revision identifies the weights. A display name can repeat across models. Supplying a new name updates it for all clients of the running service. Omit the flag to preserve it. The CLI expands a relative path before calling MCP. Registration works while the engine is busy. Use the returned `model_id` on `submit` to join the queue.

```sh
irodori info --model studio=./experiment --model preview=./step-12000.safetensors
irodori speak --models ./models --model-id fp32 --text 'こんにちは。'
```

## Global options

For local synthesis, inventory or service startup. `prepare` uses its own options below.

| Option | Meaning and default |
|---|---|
| `--model ID=PATH` | Register a directory or `.safetensors` file. Repeat with distinct names. |
| `--models DIR` | Discover checkpoint directories only |
| `--default-model ID` | Select the fallback target for requests with no ID |
| `--tokenizer DIR` | Override [tokenizer lookup](../Models/CustomModels.md#choose-a-tokenizer) |
| `--dtype fp16\|fp32` | Cast [runtime weights](../Models/Compatibility.md#precision) |
| `--decoder standard\|fast` | Default `standard` (48 kHz). `fast` returns 24 kHz |
| `--gpu-decode FRACTION` | Opt into GPU work in the final 48 kHz stage. Use a fraction from `0` (default) to `1`. For [optimized graphs](../Models/Setup.md#get-the-standard-decoder) and 4–5 s lines, try `0.17` on M4 or `0.40` on M5 Pro for serial work. In a pipeline start at `0` for RF and M4, `0.30` for MF/PDD4 or `0.40` for PDD2 on M5 Pro. Set on the server when shared. [Results and rounding](../Performance/Decoder.md). |
| `--codec DIR` | Decoder directory or upstream snapshot. On main, a Fast-only path selects Fast automatically unless you specify `--decoder` |
| `--encoder DIR` | Reference encoder directory or snapshot |
| `--reference-cache DIR` | Opt into a private [feature cache](../Reference/Voices.md#reference-cache) |
| `--adapter NAME=DIR`, `--reference NAME=FILE`, `--embedding NAME=FILE` | Register aliases. Repeat with distinct names |
| `--speakers FILE` | JSON [speaker presets](../Reference/Voices.md#speaker-defaults) |
| `--plans DIR` | Root for server-side or local named plans |
| `--model-revision [ID=]REV`, `--tokenizer-revision ID`, `--decoder-revision ID`, `--encoder-revision ID` | [Asset labels](../Models/CustomModels.md#label-custom-assets-for-jobs) for recovery and cache identity |
| `--output DIR` | Artifact root for synthesis, jobs, status and selection |
| `--micro-batch N` | [Pipeline group limit](../Internals/Scheduling.md#which-lines-share-a-tensor), 1–8. Defaults to 2 for RF with the standard decoder and 1 otherwise. Set on the process that owns the engine |
| `--mode auto\|serial\|pipeline` | Default `auto`. Pipeline for two or more standard items, serial otherwise |

### Environment

| Variable | Effect |
|---|---|
| `IRODORI_HOME` | Replaces `~/Library/Application Support/IrodoriKit` for both commands. Defaults below it are `models/` and `artifacts/`. Explicit paths win. |
| `MLX_ENABLE_TF32` | Both executables set it to `0` if unset. An explicit value takes priority. |

## Preparation

Use `--input DIR` with a local graph folder or snapshot. `prepare decoder` accepts `--type standard` (the default) or `--type fast`. `prepare encoder` has no type flag. Use `--output DIR` for an exact new directory. Defaults are under [user assets](../Models/Setup.md#where-the-commands-look). Extract a packaged decoder directly. Existing destinations are preserved. [Source layouts](../Models/Setup.md) · [Graph requirements](../Models/Compatibility.md#decoders-and-reference-encoder).

## Synthesis options

On main, read [a chapter](../Reference/SpeechRequests.md#read-long-text) with `--text-file FILE` and `--split auto`. Use repeated `--ref NAME`, `--speaker-embedding NAME` or `--continuation NAME --original-text TEXT` with registered aliases. A local command can use `--ref-wav FILE` repeatedly, `--ref-embed FILE` or `--continuation-wav FILE`. To ignore a speaker’s voice source but keep its other defaults, pass `--clear-voice`. With `--connect`, register files on the server and pass aliases only.

`speak` uses `--text`, `--reading`, `--voice`, `--style`, `--ref`, `--lora`, `--speaker`, `--seconds`, `--seed`, `--line-id`, `--take-id` and `--id`. See the [complete flag and JSON field table](../Reference/SpeechRequests.md#field-names-and-limits). `batch` takes the same controls inside each input line.

| `speak` option | Behavior |
|---|---|
| `--out FILE.wav` | Export an additional copy. Creates parents and refuses to overwrite. The reported path points to this copy. |
| `--play` | Play the reported WAV locally with `afplay` after writing JSON. Wait for playback. The saved file survives playback failure. |

## Job options

| Command | Options |
|---|---|
| `run`, `submit` | For `SOURCE` choose exactly one of `--input FILE`, `--plan NAME` and `--retry-of ID` |
| `run`, `submit` | `--request-id KEY`, `--parent-job-id ID`, `--order input\|adapter`, `--analyze true\|false`. Default input order, no analysis. With `--retry-of` omit parent, order, mode and analysis. |
| `status`, `wait`, `resume` | `--after N`, default 0. Resume event delivery at a [saved cursor](../Reference/RecordingJobs.md#read-progress-by-cursor). |
| `status` | `--limit N`, default 32, range 1–128. Connected only for `--wait-ms N`, default 0, range 0–30,000. |
| `run`, `wait`, `resume` | `--format jsonl\|json`. Default JSON Lines. |

## Input formats

- `--input FILE` on `batch`, `run` and `submit` reads a JSON array of [lines](../../Examples/batch.json) or one object per line in [JSON Lines](../../Examples/round.jsonl). Blank lines are skipped. `-` reads stdin. The decoded source data limit is 8 MiB.
- `--plan NAME` accepts a relative `.json` or `.jsonl` regular file under `--plans`. No absolute paths, parent traversal or symlinks. The file limit is 8 MiB.
- `picks --input FILE` accepts an ordered JSON array with `job_id`, `line_id` and `take_id` per element. Use `-` for stdin. Choose one ready take per line under the same output root.
- A local short batch is nonempty and has no MCP item cap. A connected batch accepts 1–32. A recording job accepts 1–4,096 takes. See [identifiers and retry rules](../Reference/RecordingJobs.md).

## JSON output

| Command | Standard output |
|---|---|
| `doctor` | Human-readable text with local paths and missing assets |
| `info` | `default_model_id`, `models` and `service` with aliases, scheduling, queue and loading state |
| `info --model-id ID`, `register-model` | [Model details](../MCP/Reference.md#inventory-fields) with `model_id`, `model_revision`, optional `label`, `assets` and `loaded`. Local inspection also returns `paths`. |
| `prepare` | `type` and prepared `path` |
| `speak`, `batch` | [Short result](../Reference/SpeechRequests.md#batches-and-results) with `model_id`, `model_revision`, `files`, `elapsed`, `rtf` and `mode` |
| `submit`, `status`, `cancel` | One [job status](../Reference/RecordingJobs.md#read-progress-by-cursor) |
| `run`, `wait`, `resume` | Default records have `type` and `job_id`. `run` begins with `submitted` and `job`. Each `event` record carries `event`. A final `summary` carries `job`. `--format json` prints only the final status object, with no event list contents. |
| `picks` | Selected clip array with identifiers, input `index`, WAV `path`, `metrics` path, `frames`, `sample_rate` and `seconds` |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Command succeeded. A status lookup can report a failed job. Inspect its state. |
| 1 | Command error, including an incomplete `doctor` check or playback failure. Diagnostics go to stderr or the doctor report. |
| 2 | A followed job finished with errors, failed, was cancelled or is blocked. |

[Server options](../MCP/SharedService.md#server-options) · [Documentation](../README.md)
