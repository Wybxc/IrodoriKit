# Command-line reference

[Install the commands and models](GettingStarted.md) first. `irodori --help` prints the local options. Both executables support `--version`. Quote paths and Japanese text in the shell. `--play` is a switch. Other options take a value. Errors go to stderr.

## Check the installation

Use `irodori doctor` for readable local diagnostics. It returns 1 if required files are missing or the checkpoint header is incompatible. `irodori info` keeps its JSON response, even when files are missing. Inspect `assets.missing` and `assets.issue`. The local response also includes `paths`. Neither command runs inference.

```sh
irodori doctor
irodori info
```

To install [local Core ML assets](Models.md#audio-decoders), choose one command for the graphs you already have.

```sh
irodori prepare decoder --input ./standard-snapshot
irodori prepare decoder --type fast --input ./fast-snapshot
irodori prepare encoder --input ./standard-snapshot
```

`--input` selects a snapshot or graph directory. Use `--models DIR` to change the root or `--output DIR` to specify one new destination. Preparation runs locally, without contacting a service or downloading files.

## Audition a line

```sh
irodori speak --text '明日、海に行きませんか？' \
  --voice '柔らかく落ち着いた声。' --style '楽しそうに。' --seed 7 --play

irodori batch --input Examples/batch.json --mode auto
printf '%s\n' '{"text":"おはよう。"}' '{"text":"いい天気ですね。"}' | irodori batch --input -
```

Run repository examples from the checkout. A short call returns one JSON object with `files` in input order, elapsed seconds, `rtf` and the actual `mode`. Each file has a zero-based index, local path, frames, sample rate, duration and metrics. Audio is mono PCM16. The elapsed time covers rendering and writing after model load. A failed synthesis discards its temporary output directory. Use a durable job for partial results.

| `speak` options | Purpose |
|---|---|
| `--text TEXT` | Required original line, up to 16,384 UTF-8 bytes |
| `--play` | Play the WAV locally with macOS `afplay` and wait for playback to finish |
| `--out FILE.wav` | Export an additional copy at this path. Creates parent directories and refuses to overwrite a file |
| `--reading TEXT` | Override the spoken form, including inline delivery tags |
| `--id ID`, `--line-id ID`, `--take-id ID` | Caller label, script position and candidate |
| `--speaker NAME` | Apply defaults from a named speaker |
| `--voice TEXT`, `--style TEXT` | Voice and delivery captions, each up to 4,096 UTF-8 bytes |
| `--lora NAME`, `--ref NAME` | Registered adapter or reference. Choose one of `--ref` and `--voice` |
| `--seed N`, `--seconds S` | Default seed 0. Omit duration to predict it or specify 0.5–60 seconds |

Combine `--out` and `--play` to save and listen. With `--out`, `files[0].path` points to the exported WAV. The original stays in the artifact directory. Playback follows JSON output. If playback fails, the WAV remains available. Both options run on the CLI client, even with `--connect`.

```sh
irodori speak --text 'また明日。' --out 'takes/line 1.wav' --play
```

`batch` and job inputs use [JSON lines or a JSON array](Jobs.md#speakers-and-takes). Keys use underscores. The JSON equivalents of `--lora` and `--ref` are `adapter` and `reference`. A local short batch has no MCP item cap. A connected short batch accepts 1–32 items.

## Run a job

```sh
irodori run --input Examples/round.jsonl --speakers Examples/speakers.json \
  --request-id scene-1 --order adapter --analyze true --format json
```

| Command | Behavior |
|---|---|
| `info` | Report local files, version labels, aliases, limits, scheduling, loaded state and queue |
| `run` | Submit and follow a job locally or through `--connect SOCKET` |
| `submit --connect SOCKET` | Print the receipt and disconnect |
| `status --job-id ID` | Read one page. Without a connection this is a read-only disk lookup |
| `wait --connect SOCKET --job-id ID` | Follow a shared job to completion |
| `resume --job-id ID` | Locally resume only this job with the original settings |
| `cancel --connect SOCKET --job-id ID` | Cancel outstanding work and retain committed results |
| `picks --input FILE --output DIR` | Resolve [selected takes](Jobs.md#choosing-takes-for-editing) to WAV and metadata paths offline |

- Supply one of `--input FILE` (`-` for stdin), `--plan NAME` or `--retry-of ID` to `run` or `submit`. A plan name is relative to `--plans` on the machine running the service.
- `--request-id KEY` makes identical submissions idempotent. Use a new key and `--parent-job-id ID` for a creative change. A technical retry reuses the original settings. Omit order, mode, analysis and parent flags on retries.
- `--order input|adapter` selects execution order. `--analyze true|false` enables optional quiet ranges and text rate. The defaults are input order and no analysis.
- `--after N` resumes event delivery for status, wait or resume. `status` accepts `--limit 1...128` and, when connected, `--wait-ms 0...30000`.
- `run`, `wait` and `resume` emit JSONL by default. `--format json` returns one final summary. Success exits 0. A command error exits 1. A followed job that ends with errors, cancellation or a blocked state exits 2. Inspect the state even when an offline query exits 0.

## Configure local assets

These settings belong on the local command or the server process. With `--connect` the service owns the paths, aliases and queue. [Shared service examples](MCP.md#shared-service) cover starting and stopping it.

| Options | Defaults and scope |
|---|---|
| `--models DIR`, `--output DIR` | `models/` and `artifacts/` under `IRODORI_HOME` or, by default, `~/Library/Application Support/IrodoriKit` |
| `--precision fp16\|fp32` | Select the checkpoint folder, default `fp16` |
| `--model PATH`, `--tokenizer DIR` | A checkpoint directory or an individual `.safetensors` file overrides the folder selection. The tokenizer can be provided separately |
| `--dtype fp16\|fp32` | [Runtime precision](Models.md#precision). Omit to preserve FP16 or FP32 storage |
| `--decoder standard\|fast`, `--codec DIR` | 48 kHz standard by default. A custom codec path must match this choice |
| `--adapter NAME=DIR`, `--reference NAME=FILE` | Repeat to register local aliases, once per name |
| `--encoder DIR` | Override the reference encoder location, default `models/reference` |
| `--reference-cache DIR` | Opt into [reference feature reuse](Models.md#reuse-and-identity) |
| `--speakers FILE`, `--plans DIR` | Local JSON presets and an optional root for named plans |
| `--model-revision ID`, `--tokenizer-revision ID`, `--decoder-revision ID`, `--encoder-revision ID` | [Version labels for custom files](Models.md#reuse-and-identity) |
| `--mode auto\|serial\|pipeline` | Automatic scheduling unless overridden. A per-request mode can override the server |

For long-lived use, `irodori-mcp` also accepts `--idle-seconds N` and `--queue-limit N`. `MLX_ENABLE_TF32` defaults to `0` in both executables unless set by the caller.
