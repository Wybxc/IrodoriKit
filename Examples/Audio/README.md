# A voice comparison and a short scene

These recordings are synthetic. They use v5 Small FP16 with 40 flow steps, the standard 48 kHz decoder, predicted durations and no reference audio. The listening copies are mono MP3 at 160 kb/s. IrodoriKit itself writes PCM16 WAV.

- [Default](default.mp3), [voice caption](voice-design.mp3) and [the same caption with LoRA](lora.mp3) all read `明日の朝、海まで散歩に行きませんか？` with seed 42.
- [Dialogue](dialogue.mp3) alternates the original and adapted voices. The three unmodified WAVs were joined with 250 ms of silence between lines. [Script](dialogue.jsonl) · [Speakers](speakers.json)

## Reproduce

Follow the [setup guide](../../Docs/GettingStarted.md), extract the optional [caption adapter](https://github.com/Wybxc/IrodoriKit/releases/download/v0.2.0/IrodoriKit-Caption-LoRA-v1.tar.gz) and point `ROLE` at the directory with `adapter_config.json`. Run from the repository root with the model location set in `IRODORI_HOME`.

```sh
ROLE=/absolute/path/to/IrodoriKit-Caption-LoRA-v1
irodori batch --input Examples/Audio/comparison.jsonl --adapter "low=$ROLE"
irodori run --input Examples/Audio/dialogue.jsonl --speakers Examples/Audio/speakers.json \
  --adapter "low=$ROLE" --request-id dawn-dialogue-01
```

## How the adapter was made

The rank-9 PEFT adapter changes one linear layer, `caption_encoder.projector`. It fits a single source caption (`明るく澄んだ女性の声。`) to a target caption (`落ち着いた低い男性の声。`). No recordings or third-party voice adapters were used. Treat it as a demonstration of switching and restoration for this particular prompt. Results on other descriptions are untested.

For this pair the caption backbone produced nine tokens each. Let `X` be the source hidden states (9 × 768) and `Y` and `T` the corresponding source and target caption projector outputs before final normalization (9 × 512). With `G = X Xᵀ` and `λ = 10⁻⁵ trace(G) / 9`, the FP32 factors are `A = (G + λI)⁻¹ X` and `B = (T − Y)ᵀ`. Rank and alpha are both 9. Adding `B A` to the projector weight steers this caption toward the target while leaving the remaining layers unchanged.

A local Japanese ASR check on the source WAVs recovered the intended readings, allowing for punctuation and equivalent kanji. It does not establish naturalness or speaker similarity. Listen to the clips for those judgments. The [original model terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) apply.
