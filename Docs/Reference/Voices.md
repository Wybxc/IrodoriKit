# Voice conditioning and speaker presets

V4.1 uses a single `caption` for voice and delivery. A line overrides its speaker’s caption independently of `reference`. Use a separate preset for v5.

For v5, choose the voice identity first, then the delivery for this line. A description, recordings, an embedding or no explicit voice can be used for identity. Style and a compatible adapter can accompany any of those choices.

| Control | Example | Provided by |
|---|---|---|
| Voice description | `"voice":"柔らかい低めの声。"` | RF and PDD only. MeanFlow rejects this field even when inherited from a speaker |
| Reference audio | `"reference":"studio"` | v4.1 or v5 speaker conditioning from encoded audio |
| Delivery | `"style":"少し急いで。"` or [scoped tags](SpeechRequests.md#inline-tags) | Model style and text controls |
| PEFT weights | `"adapter":"lead"` | IrodoriKit registration and switching of compatible external weights |
| Speaker preset | `"speaker":"host"` | IrodoriJobs defaults shared by CLI and MCP |
| Encoded features | `--reference-cache DIR` | Optional IrodoriKit reuse across launches |

## Speaker defaults

A speaker profile is a JSON object keyed by role name. Here `lead` and `studio` are previously registered aliases.

```json
{
  "host": {"version":"2","adapter":"lead","reference":"studio","style":"自然に","seed":7},
  "guest": {"voice":"明るい声。","style":"楽しそうに"}
}
```

Pass the profile file with `--speakers FILE` or supply `ServiceConfiguration.speakers`. An MCP client chooses from `service.speakers` in `irodori_info({})`. The request chooses the base model for the entire batch or job. [The example cast](../../Examples/speakers.json) needs no private recordings or adapters.

1. Look up the named speaker, if present. An unknown name is an error.
2. Choose at most one of `voice`, `reference`, `references` and `embedding`. Setting one on a line replaces the entire preset identity. Omit all four to inherit the preset identity. To suppress it, omit all four and set `"clear_voice":true` or pass `--clear-voice`. Caption, style, adapter and timing defaults still apply.
3. Resolve `adapter`, `caption`, `style`, `seconds` and `seed` independently. A supplied value takes priority over the speaker value. An omitted or null field inherits. After inheritance, the seed defaults to zero and an absent duration enables prediction.
4. Resolve any aliases against the engine's registered files. The adapter is independent of the description or recording.

For example, `{"text":"おはよう。","speaker":"host","voice":"静かな声。","seed":0}` uses `lead`, the new description, `自然に` and seed 0. The recording is no longer selected. To omit the inherited adapter, use a speaker without one or supply the needed fields without a preset.

A speaker's `version` is a string. Omit it to derive a short identifier from the profile. Use a new version when changing a profile or asset in place. Previously submitted jobs retain their [recorded configuration](RecordingJobs.md#versioning-and-recovery).

## Choose a speaker source

The following additions require a [build from main](../../CONTRIBUTING.md#build). Released v0.6.0 supports one recording up to 30 seconds.

**Speaker Inversion** uses a trained upstream `.speaker.safetensors` file with `speaker_embedding` shaped `[tokens, 768]` or `[1, tokens, 768]` for Small. Use the base model used during training. A matching width alone cannot guarantee voice transfer between checkpoints. This loads an existing embedding with the default masked speaker guidance. No reference encoder or training tools are needed.

```sh
irodori speak --ref-embed ./host.speaker.safetensors --text 'おはよう。' --out host.wav
```

For jobs or MCP, register `--embedding host=./host.speaker.safetensors` at startup and use `{"text":"おはよう。","embedding":"host"}`. A connected CLI uses `--speaker-embedding host`. You can also set `embedding` on a preset.

**Multiple recordings** work best with clean clips of one authorized speaker. Try 10–30 seconds in total first. Each recording is normalized and encoded independently. Latents are concatenated in order, then capped at the model's `max_reference_seconds` (120 seconds on released Small checkpoints, 30 seconds when `ref_max_seconds` is absent). Later recordings can be partially or completely skipped. For a single recording, the engine takes the beginning before measuring loudness. For multiple recordings it measures each contributing clip in full before truncating the combined reference. At 25 frames/s, `metrics.referenceFrames` gives the length used after patch handling. v4 drops an incomplete four-frame patch at the end of the combined sequence. v5 retains it.

```sh
irodori speak --encoder ./encoder --ref-wav a.wav --ref-wav b.wav --text 'おはよう。' --out multi.wav
```

For registered recordings use repeated `--ref a --ref b` or `{"text":"おはよう。","references":["a","b"]}`. A single `reference` still works. A v4 caption or v5 style can accompany either identity source. LoRA remains independent.

## Use a recording

Register a local, authorized, non-silent 48 kHz mono or stereo recording of at least 40 ms. Supply the [reference encoder](../Models/Setup.md#reference-encoder) even when using the Fast Decoder. The encoder is unnecessary for text descriptions alone.

| Interface | Register | Select |
|---|---|---|
| CLI | `--reference studio=./studio.wav` | `--ref studio` |
| MCP | Register on `irodori-mcp` at startup | `"reference":"studio"` |
| Swift | `EngineOptions.references` and `referenceEncoder` | `SpeechRequest(text: "おはよう。", voice: .recordings(["studio"]))` |

Use recordings only with permission for the intended voice and use. Paths stay on the server Mac. Tool arguments use aliases.

## Switch adapters

Register a directory as `--adapter lead=/path/to/peft` or in `EngineOptions.adapters`. Select a single adapter per line with `--lora lead` or `"adapter":"lead"`. No merged file is required. Each switch starts from the base checkpoint. A line with no effective adapter uses that base.

Adapter aliases are shared by the service. A matching tensor shape only establishes that the adapter can be applied. Check which base checkpoint it was trained against and audition that combination. If two characters need different base checkpoints, [submit separate jobs](../MCP/Models.md#render-or-queue-a-recording).

[PEFT compatibility](../Models/Compatibility.md#adapters) · [Multi-adapter example](../Models/CustomModels.md#load-a-peft-adapter)

## Reference cache

The engine can reuse encoded audio in memory. For reuse across launches, set `--reference-cache DIR` or `EngineOptions.referenceCache` to a private directory. Keep the encoder revision accurate. The reusable features depend on the recording, codec ID, reference limit, encoder revision and normalization. Switching adapters still applies the selected model's speaker conditioning.

Treat cached features as private voice data. Remove relevant cached data and restart any live engines when revoking a voice. The cache never replaces the need for authorized source material.

[Try a voice](../CLI/Synthesis.md) · [Register aliases on a shared service](../MCP/SharedService.md) · [Swift voices](../Swift/Inference.md#register-voices-once)
