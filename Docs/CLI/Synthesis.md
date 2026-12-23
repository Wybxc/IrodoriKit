# Direct a voice from Terminal

Start with a [working installation](GettingStarted.md) and a writable directory. Each example uses a new filename. If you repeat one, change the filename or omit `--out` to use an automatically named file.

## Generate one clip

```sh
irodori speak --text 'また明日。' --out goodbye.wav
```

Open `goodbye.wav`. Add `--play` to listen at the end of a command. The JSON response tells you the path, duration and sample rate.

## Describe a voice

Start with a short description of who is speaking. Keep the same text and seed while auditioning changes.

```sh
irodori speak --text 'また明日。' --voice '柔らかく落ち着いた声。' \
  --seed 7 --out calm.wav
```

## Change the delivery

Keep the voice and ask for a brighter delivery. Use a scoped tag such as `<soft>…</soft>` when only a phrase should change.

```sh
irodori speak --text 'また明日。' --voice '柔らかく落ち着いた声。' \
  --style '楽しそうに。' --seed 7 --out cheerful.wav
```

A description and a style are cues. [Voice rules](../Reference/Voices.md) explain how they interact with recordings and presets.

## Correct pronunciation

Preserve the spelling of the script while spelling out how the entire line should sound. Here the script keeps “AI”.

```sh
irodori speak --text '次はAIの話です。' --reading '次は、エーアイの話です。' \
  --out reading.wav
```

If a tag seems to have no effect, check that it appears in the spoken form. [See supported tags](../Reference/SpeechRequests.md#inline-tags).

## Use a reference recording

With the [reference encoder](../Models/Setup.md#reference-encoder) installed, register a permitted, non-silent 48 kHz recording and select its name. Replace the path with your own file.

```sh
irodori speak --reference studio=./studio.wav --ref studio \
  --text 'こんにちは。' --style '穏やかに。' --out reference.wav
```

Use a recording or a voice description for identity. Keep `--style` for the performance. If the encoder or file is missing, run `irodori doctor --reference studio=./studio.wav`.

## Try a LoRA adapter

Use the directory containing your [PEFT files](../Models/Compatibility.md#adapters). The alias `lead` is available for this invocation.

```sh
irodori speak --adapter lead=./my-lora --lora lead \
  --text '行きましょう。' --out lead.wav
```

To compare the same line with the base voice, omit both adapter flags. For several voices in one run, [register multiple aliases](../Models/CustomModels.md#load-a-peft-adapter).

## Generate several clips

Feed one object per line to `batch`. The response lists the WAVs in input order.

```sh
printf '%s\n' '{"text":"おはよう。"}' '{"text":"いい天気ですね。"}' |
  irodori batch --input -
```

For a reusable file, save this [example](../../Examples/batch.json) as `batch.json`.

```json
[
  {"id":"greeting","text":"おはようございます。","voice":"明るい女性の声。","seed":42},
  {"id":"reply","text":"今日はどこへ行きましょうか？","style":"落ち着いて","seed":43}
]
```

```sh
irodori batch --input batch.json
```

Use [a recording job](Recording.md) if you want to pick between candidates, resume after interruption or keep successful lines when another fails.

## Control duration and randomness

Let the model predict the length for a first listen. To fit a time slot, compare two seeds at a fixed duration.

```sh
irodori speak --text '出発しましょう。' --seconds 2.1 --seed 41 --out take-a.wav
irodori speak --text '出発しましょう。' --seconds 2.1 --seed 42 --out take-b.wav
```

If words sound rushed, increase `--seconds` or omit it. For a timeline, use the [returned audio frame count](../Reference/SpeechRequests.md#batches-and-results).

## Choose output files

`--output DIR` sets the managed recording root. `--out FILE.wav` exports an additional named copy of one clip. With both flags, `files[0].path` points to your named copy.

```sh
irodori speak --text 'また明日。' --output ./session --out 'cuts/goodbye 1.wav'
```

If playback fails, open the saved path with a player and check the Mac’s selected audio output. If the named file exists, choose another name. Existing files are preserved.

[Record a dialogue](Recording.md) · [Command reference](Reference.md) · [Documentation](../README.md)
