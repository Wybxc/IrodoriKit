# Models, decoders and voices

IrodoriKit uses a local speech checkpoint, its tokenizer and one audio decoder. A reference recording also needs the reference encoder. For a new installation, [set up FP16 and the standard decoder](GettingStarted.md#prepare-the-default-assets).

The runtime never fetches models, runs repository code or writes converted checkpoints. The optional download examples use the external [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). You can supply the same files from another source.

## Choose a checkpoint

IrodoriKit implements v5 Small rectified flow (RF) with the original 40-step sampler.

| Checkpoint | Configuration | How to select it |
|---|---|---|
| [Aratako original FP32](https://huggingface.co/Aratako/Irodori-TTS-v5-Small/tree/041d283300abd513046421c706165700e0b2c1dd) | Embedded in the safetensors header | `--model PATH` or `--precision fp32` under the standard layout |
| [MLX FP16](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16/tree/9979d5f4ee39f402815b32dd55e334a848c206bb) | Adjacent `config.json` | Default `fp16/` directory or `--model PATH` |
| Compatible full fine-tune | Complete RF weights, matching configuration and tokenizer | `--model PATH` |

[MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) and [PDD](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) generators require different sampling algorithms. Quantized models, training states, optimizer files, PyTorch pickle checkpoints and adapter-only files cannot serve as the base model.

## Use an upstream checkpoint

If the standard decoder is already installed, point `--model` directly at the local directory. Omit `--dtype` to preserve original FP32 or FP16 weights.

```sh
irodori doctor --model ./Irodori-TTS-v5-Small
irodori speak --model ./Irodori-TTS-v5-Small --text 'こんにちは。' --play
```

To obtain the original FP32 files in the standard layout, allow about 4.8 GB and run the following.

```sh
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download Aratako/Irodori-TTS-v5-Small \
  --revision 041d283300abd513046421c706165700e0b2c1dd \
  model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp32"
irodori speak --precision fp32 --text 'こんにちは。'
```

### Fine-tuned exports

A directory selects `model.safetensors`. For an [upstream inference export](https://github.com/Aratako/Irodori-TTS/blob/main/convert_checkpoint_to_safetensors.py) with another filename, pass the file itself. You can leave several checkpoints in the same directory.

```sh
irodori speak --model ./experiment/checkpoints/step-12000.safetensors \
  --tokenizer ./experiment/tokenizer --dtype fp16 --text 'また明日。'
```

The engine reads `config_json` and `text_encoder_config_json` from the upstream checkpoint. A nested `text_encoder_config` in `config_json` also works. If neither supplies the encoder settings, put the matching ModernBERT `text_encoder_config.json` beside the checkpoint. The vocabulary may describe the base tokens or include the exported control tokens. MLX exports use the neighboring `config.json`.

The tokenizer directory contains `tokenizer.json` and `tokenizer_config.json`. An explicit `--tokenizer DIR` wins. Otherwise the loader checks `tokenizer/` beside the file and then one directory above, matching [upstream lookup](https://github.com/Aratako/Irodori-TTS/blob/main/irodori_tts/checkpoint.py). Keep the original vocabulary and control tokens. An export must provide the complete inference weights. Common `model.`, `module.` and `_orig_mod.` wrappers are resolved at load time.

## Precision

| Option | Effect |
|---|---|
| `--precision fp16` or `--precision fp32` | Select the checkpoint subdirectory under the model root. The default is `fp16`. |
| `--model PATH` | Select a specific file or directory instead of using that subdirectory. The header determines the stored precision. |
| `--dtype fp16` or `--dtype fp32` | Cast floating-point weights in memory during loading. The source file stays unchanged. |

For example, run the **original FP32 checkpoint with FP16 weights in memory**.

```sh
irodori info --precision fp32 --dtype fp16
irodori speak --precision fp32 --dtype fp16 --text 'おはようございます。'
```

In `info`, `assets.precision` is the storage dtype of the input projection, `assets.configuration` identifies the configuration source, and the top-level `precision` is the runtime weight dtype. The example reports `fp32` on disk and `fp16` in memory. Each rendered file records its actual `metrics.precision`.

- Preconverted FP16 saves disk space and avoids extra casting work and peak memory during load. Widening FP16 to FP32 cannot restore lost information.
- The duration predictor's integer lookup table stays integer. Numerically sensitive operations such as normalization and LoRA accumulation can still use FP32.
- A compatible BF16 export needs an explicit `--dtype fp16` or `--dtype fp32`. This path was tested with a locally generated BF16 variant of the upstream checkpoint. Native BF16 execution is unsupported.

## File layout

The commands use `~/Library/Application Support/IrodoriKit` unless `IRODORI_HOME` names a different data directory. The two commands share these defaults across working directories. The Swift libraries take explicit URLs.

```text
IrodoriKit/
  models/
    fp16/       model.safetensors, config.json, tokenizer/
    fp32/       model.safetensors, tokenizer/
    standard/   five .mlmodelc directories
    fast/       ANE64.mlmodelc, ANE128.mlmodelc
    reference/  dacvae_encode_stats.mlmodelc
  artifacts/    generated WAVs and jobs/
```

- `--models DIR` replaces the entire `models/` root. `--model PATH`, `--codec DIR` and `--encoder DIR` override the corresponding locations individually. `--output DIR` on synthesis commands changes the artifact root.
- `irodori doctor` checks local files including registered adapter and recording paths, the safetensors header, model configuration and projection dimensions. `irodori info` reports the same findings in JSON with local `paths`. Full tensor and Core ML loading happens during inference.
- For a shared session, configure paths on `irodori-mcp`. A service reuses the first asset inventory. Restart it after changing local files.

## Audio decoders

| Choice | Output | Source |
|---|---|---|
| `--decoder standard` (default) | 48 kHz mono | [Core ML DACVAE](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16) |
| `--decoder fast` | 24 kHz mono | [Core ML Fast Decoder](https://huggingface.co/AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML/tree/v0.1.0/ane) and inverse FFT |

### Standard decoder

[Default setup](GettingStarted.md#prepare-the-decoder) downloads only decoder graphs from the MF distribution. The speech generator still comes from your selected RF checkpoint.

Have an existing upstream snapshot? Use `--codec` with the repository root or its `fp16/` folder. This also works with a complete prepared directory.

```sh
irodori speak --model ./my-model --codec ./upstream-codec --text 'こんにちは。'
```

For repeated use or to make the installation independent of the download cache, prepare a local copy once.

```sh
irodori prepare decoder --input ./upstream-codec/fp16 --type standard --output ./models/standard
irodori speak --model ./my-model --codec ./models/standard --text 'こんにちは。'
```

Preparation selects `decoder_stage_0`, `decoder-stage1`, `decoder_stage_2_2d_fixed_w128`, `decoder_stage_2_2d_fixed_w768` and `decoder_stage_3_2d_fixed_w1536`. These are compiled `.mlmodelc` directories. The 768-wide graph in the pinned snapshot shares weights with the 128-wide graph. Preparation supplies the missing file. With a direct snapshot, the decoder creates a temporary copy of that graph only when a longer utterance needs it.

### Fast decoder

```sh
FAST_SOURCE="$(hf download AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML \
  --revision v0.1.0 --include 'ane/ANE64.mlmodelc/*' --include 'ane/ANE128.mlmodelc/*' --quiet)"
irodori prepare decoder --type fast --input "$FAST_SOURCE"
irodori speak --decoder fast --text 'こんにちは。'
```

Fast needs both ANE64 and ANE128 windows. For direct use, pass `--decoder fast --codec DIR` with the snapshot root or its `ane/` folder. On tested M4 and M5 Pro systems Core ML returned complete waveforms while reporting an ANE compilation error. [Device placement remains unconfirmed](Performance.md).

### Preparation rules

`prepare decoder` defaults to `--type standard`. The other choices are `prepare decoder --type fast` and `prepare encoder`. Use `--models DIR` to select a model root, or `--output DIR` to choose the exact **new** destination directory. Omit both to use `models/standard`, `models/fast` or `models/reference` under the data directory.

Preparation copies selected graph files from a local directory, resolves file links to the actual bytes, checks for missing or empty required files and publishes the directory together. It leaves the snapshot untouched. An existing destination is preserved. Choose a new destination for an update and test it with `--codec` or `--encoder` before switching.

## LoRA adapters

A compatible [PEFT adapter](https://huggingface.co/docs/peft/developer_guides/checkpoint) directory contains `adapter_config.json` and `adapter_model.safetensors`. Register an alias and select it for a single line.

```sh
irodori speak --adapter role=./my-lora --lora role --text 'おかえり。'
```

For multiple voices, register each directory once and name the adapter on each line.

```sh
printf '%s\n' \
  '{"text":"おはよう。","adapter":"alice"}' \
  '{"text":"今日もいい天気ですね。","adapter":"bob"}' |
  irodori batch --adapter alice=./alice-lora --adapter bob=./bob-lora --input -
```

The loader accepts plain linear A/B pairs in FP16, FP32 or BF16, with uniform rank and `alpha/r` scaling. It recognizes ordinary PEFT exports and a single named slot such as `lora_A.default.weight`. A full `duration_predictor` saved through `modules_to_save` is supported, including a saved-module wrapper. Missing partners, duplicate targets, incomplete duration heads and incompatible shapes cause an error. DoRA, rsLoRA, per-layer rank or alpha, extra trained biases and quantized base weights are unsupported.

Deltas accumulate in FP32 and return to the target parameter dtype. Each switch starts from the unmodified base weights in memory. Use a line without an adapter or inherited adapter to return to the base voice. See [recording jobs](Jobs.md) for persistent speaker presets.

## Reference audio

Only recorded references require the [encoder](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16/dacvae_encode_stats.mlmodelc). Both decoders use the same encoder.

```sh
ENCODER_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/dacvae_encode_stats.mlmodelc/*' --quiet)"
irodori prepare encoder --input "$ENCODER_SOURCE"
```

Use a non-silent 48 kHz mono or stereo recording between 40 ms and 30 seconds. Obtain permission for the voice and its intended use.

```sh
irodori speak --reference speaker=./reference.wav --ref speaker \
  --text 'こんにちは。' --style '穏やかに。'
```

Use `--encoder DIR` for an existing snapshot, its `fp16/` folder or the encoder graph itself. Choose either a recording or `--voice` for the voice identity. A style description works with either.

## Reuse and identity

Keep assets immutable while a service runs. Set `--model-revision`, `--tokenizer-revision`, `--decoder-revision` and `--encoder-revision` for custom assets. The default layout assumes the pinned revisions above. Explicit model, codec and encoder paths use `local` by default. The tokenizer follows the model revision unless given a separate path or revision. The runtime never hashes base-model weights. See [job compatibility](Jobs.md#versioning-and-recovery) for voice file identity.

Reference features live in memory by default. Set `--reference-cache DIR` to a private directory for reuse across launches. Under `dacvae-v1/`, the key combines recording content, encoder revision and normalization settings. Remove cached features when revoking a voice. The speaker network runs again for each adapter.

Model and codec terms are separate from the code. Follow the [model author's usage restrictions](https://huggingface.co/Aratako/Irodori-TTS-v5-Small#-license--ethical-restrictions). This port does not apply SilentCipher watermarking. Identify generated speech as synthetic when sharing it.
