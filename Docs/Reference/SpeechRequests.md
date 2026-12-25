# Speech requests

A request asks for one complete utterance. Use a `SpeechRequest` for raw Swift inference. The CLI, MCP and `IrodoriJobs` accept a `Line` that can retain the original script, apply speaker defaults and identify a take before forming that request.

## Keep the script and spoken form

```json
{"line_id":"001","take_id":"A","speaker":"host","text":"次はAIの話です。","reading":"次はエーアイの話です。","seed":41}
```

The displayed script contains “AI”. The model receives the full reading with “エーアイ”. `reading` replaces the **whole** spoken string. Include any delivery tags in that string. Leave it out to speak `text`. The original script remains in a recording job even when a reading is supplied. Raw Swift callers put the desired spoken form directly in `SpeechRequest.text`.

## Field names and limits

The JSON column applies to CLI batch files, MCP tool arguments and encoded `Line` values. The CLI column lists single-line flags. All byte limits count UTF-8 bytes.

| JSON | CLI | Swift property | Meaning |
|---|---|---|---|
| `text` | `--text` | `text` | Required nonblank script, up to 196,608 bytes |
| `reading` | `--reading` | `Line.reading` | Optional nonblank spoken form, up to 196,608 bytes |
| `caption` | `--caption` | `caption` | v4.1. Combined voice and delivery description, up to 4,096 bytes. May accompany a reference |
| `voice` | `--voice` | `voice: .description(...)` | v5 RF and PDD. Describe the voice, up to 4,096 bytes |
| `style` | `--style` | `style` | v5. Describe the delivery, up to 4,096 bytes |
| `adapter` | `--lora` | `adapter` | Registered LoRA name |
| `reference` | `--ref` | `voice: .recordings([name])` | Registered recording name, mutually exclusive with `voice` |
| `references` | Repeat `--ref` or local `--ref-wav FILE` | `voice: .recordings(names)` | Ordered recording aliases from one speaker |
| `embedding` | `--speaker-embedding NAME` or local `--ref-embed FILE` | `voice: .embedding(name)` | Registered [Speaker Inversion](Voices.md#choose-a-speaker-source) identity |
| `continuation` | `--continuation NAME --original-text TEXT` | `continuation` | v5 history and transcript |
| `split` | `--split auto` or `--split single` | `split` | Automatic splitting by default |
| `speaker` | `--speaker` | `Line.speaker` | Named [speaker defaults](Voices.md#speaker-defaults) |
| `seconds` | `--seconds` | `seconds` | Numeric target duration, 0.5 through 60 seconds. v4 defaults to a 30-second ceiling |
| `seed` | `--seed` | `seed` | Integer random seed, default 0 |
| `id` | `--id` | `id` | Optional caller label, at most 128 bytes |
| `clear_voice` | `--clear-voice` | `Line.clearVoice` | Ignore the preset identity and retain its other defaults |
| `line_id` | `--line-id` | `Line.lineID` | Script position in [a recording](RecordingJobs.md#identify-a-take) |
| `take_id` | `--take-id` | `Line.takeID` | Alternative performance of a line |

Model limits apply **after** normalization and tokenization as well. v4.1 Small allows 256 text tokens and 512 caption tokens. See [v4 delivery](../MCP/Delivery.md#irodori-tts-v4). The recommended v5 checkpoint allows 1,024 text tokens and 256 tokens per caption, including any added prefix or start token. Automatic splitting only applies to the spoken transcript. A job's `normalized_text` and Swift `Speech.normalizedText` show the transcript that was tokenized.

## Continue a recording

Use a [build from main](../../CONTRIBUTING.md#build) for continuation, embeddings, multiple references and automatic splitting. With v5, supply a 48 kHz recording, its accurate transcript and only the new words as `text`. Include punctuation and delivery tags in the original transcript. The engine joins the two texts without inserting a separator, predicts the duration of the new words and returns only the new audio.

```sh
irodori speak --encoder ./encoder --continuation-wav previous.wav \
  --original-text 'あの日のことは、' --text '今でもよく覚えています。' --out next.wav
```

Register `--reference previous=previous.wav` on the service for the equivalent MCP or job request.

```json
{"text":"今でもよく覚えています。","continuation":{"audio":"previous","original_text":"あの日のことは、"}}
```

History is separate from speaker identity. It can carry the voice alone or accompany one permitted speaker source. The full text must fit the text window. The released v5 audio window is 60 seconds, including at least one second of reserved room for history, so the new target is capped at 59 seconds. The engine keeps the most recent history that fits. `metrics.historyFrames` reports the retained length at 25 Hz. Loudness measurement streams through the full recording before the engine selects the history tail. The decoder sees up to one second of left context, removed from the returned WAV.

## Read long text

```sh
irodori speak --text-file chapter.txt --out chapter.wav
```

Use UTF-8 or pass `--text-file -` for stdin. With automatic duration, both families first try one pass. Token overflow or an overlong duration estimate triggers splitting near sentence or phrase boundaries, aiming for about 100 spoken characters at normal speed. Oversized sections split again. Keep a scoped tag short enough for one pass. There are at most 512 parts. Explicit seconds or continuation always select one pass. Use `--split single` to reject token overflow and bound the predicted duration to one window.

Each take has its own first segment. Without recordings or an embedding, later segments reuse its generated latent instead of repeating a v5 voice description. Each segment advances the seed by one. Segments use 300 ms of silence between them. You receive one WAV, with individual passes in `metrics.chunks`. The outer stage intervals summarize measured work. Use the WAV frame count for playback timing. Recovery and cancellation operate at take boundaries. Interrupted takes restart from their beginning. Submit separate lines for incremental delivery.

## Inline tags

For v5, a short English cue in square brackets can describe the next words (`[hesitant]あのね。`) or request a sound at that point (`[sharp inhale]`). For a clip without words, a single event can occupy the entire spoken form. The [MCP delivery guide](../MCP/Delivery.md) shows when to use each kind, including how to keep the original script intact.

Use a matching opening and closing tag around the words to affect. For example, `ここは<soft>静かに</soft>話しましょう。` asks for softer delivery of one phrase. The documented v5 Small vocabulary includes `whisper`, `emphasis`, `soft`, `fast`, `slow`, `stress` and `forceful`. Use the vocabulary shipped with your checkpoint. Tags are model cues, with no guarantee of a specific duration or text alignment.

## Duration and repeatability

Unless a speaker supplies a duration, omitting `seconds` uses the checkpoint's duration predictor. Provide a duration for an export without one. An explicit duration constrains the whole utterance. The model's time range still applies. An overly short target can make speech hard to understand.

Keep the seed and all other inputs fixed to compare a single change. Vary the seed to audition alternatives. The same seed alone does not guarantee identical samples across model revisions, precisions or hardware. Use the returned audio frame count and sample rate for exact edit timing.

## Batches and results

| Interface | Request | Delivery |
|---|---|---|
| [CLI](../CLI/Reference.md#input-formats) | JSON array or JSON Lines | One result with `files` in input order |
| [MCP](../MCP/Reference.md#synchronous-tools) | `irodori_batch` with an `items` array | One result with ordered `files`, up to 32 lines |
| [Swift](../Swift/Inference.md#render-an-ordered-batch) | `[SpeechRequest]` | Awaited `(index, Speech)` callback in input order |
| [Recording job](RecordingJobs.md) | Up to 4,096 takes | Completion events and a final input-ordered manifest |

Each line has independent controls and a complete waveform. For a synchronous CLI or MCP result, each `files[]` entry has a zero-based `index`, absolute `path`, `frames`, `sampleRate`, `seconds` and `metrics`. Caller labels are present when supplied. Divide `frames` by `sampleRate` for duration. The nested `metrics.frames` measures latent frames. Job outputs use `sample_rate` for the audio rate.

The CLI and MCP server record `model_id` and `model_revision` once for the whole short result. Set `model_id` at the [top of an MCP request](../MCP/Models.md#render-or-queue-a-recording) or pass `--model-id` to the CLI. Keep each batch on one checkpoint.

The short result also has the effective `mode`, `elapsed` and `rtf` (elapsed seconds divided by generated seconds). This interval includes writing the managed WAVs after model load. A failed short call discards its managed batch. To keep successful neighboring takes, use a job.

[Voice rules](Voices.md) · [Recordings](RecordingJobs.md) · [Documentation](../README.md)
