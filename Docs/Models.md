# Local models, voices and decoders

IrodoriKit reads files you provide. Model acquisition, conversion, version selection and removal stay outside the runtime. The [first utterance guide](GettingStarted.md#prepare-the-default-assets) prepares the FP16 model and standard decoder with the external Hugging Face CLI.

## Choose a checkpoint

Both checkpoints use v5 Small's original 40-step rectified flow sampler. The Small MF and PDD2 distilled checkpoints use different sampling recipes and are unsupported here. The standard Core ML **codec** comes from the MF distribution. Its speech generator is never loaded.

| Local folder | Source | Precision and configuration |
|---|---|---|
| `fp16/` | [mlx-community conversion](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16/tree/9979d5f4ee39f402815b32dd55e334a848c206bb) | FP16, `config.json` next to weights |
| `fp32/` | [Aratako original](https://huggingface.co/Aratako/Irodori-TTS-v5-Small/tree/041d283300abd513046421c706165700e0b2c1dd) | FP32, configuration embedded in the safetensors header |
| `standard/` | [48 kHz DACVAE graphs](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16) | Core ML, 48 kHz mono |
| `fast/` | [Fast Decoder graphs](https://huggingface.co/AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML/tree/v0.1.0/ane) | Core ML and inverse FFT, 24 kHz mono |
| `reference/` | [Reference encoder](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16/dacvae_encode_stats.mlmodelc) | Only used for registered recordings |

## File layout

Each checkpoint needs `model.safetensors`, `tokenizer/tokenizer.json` and `tokenizer/tokenizer_config.json`. Keep the complete directories for the compiled Core ML models, including their weights. Either real directories or links to the corresponding local directories work.

```text
models/
  fp16/       config.json, model.safetensors, tokenizer/
  fp32/       model.safetensors, tokenizer/
  standard/   decoder_stage_0.mlmodelc/
              decoder-stage1.mlmodelc/
              decoder_stage_2_2d_fixed_w128.mlmodelc/
              decoder_stage_2_2d_fixed_w768.mlmodelc/
              decoder_stage_3_2d_fixed_w1536.mlmodelc/
  fast/       ANE64.mlmodelc/, ANE128.mlmodelc/
  reference/  dacvae_encode_stats.mlmodelc/
```

Only the chosen checkpoint and decoder are required for a text-only call. `--models DIR` changes the root. `--model DIR` and `--codec DIR` override individual directories. The reference encoder remains under `--models`. Use `irodori info --models "$M"` to inspect the declared configuration, readable files, safetensors header and observed dtype. Entries in `missing` or a reported `issue` are diagnostics. Successful inspection does not guarantee every tensor, tokenizer or Core ML graph will load. A service reports its first inventory until restart.

## Optional assets

Set the same root used during setup. Run the commands only for the assets you want. Create each link once in a fresh location.

```sh
export IRODORI_HOME="$HOME/Library/Application Support/IrodoriKit"
M="$IRODORI_HOME/models"
mkdir -p "$M"
```

Use `--precision fp32` for the original model.

```sh
hf download Aratako/Irodori-TTS-v5-Small \
  --revision 041d283300abd513046421c706165700e0b2c1dd \
  model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$M/fp32"
```

Use `--decoder fast` for 24 kHz audio. Both window sizes are needed. On tested M4 and M5 Pro systems Core ML returned full waveforms while reporting an ANE compilation error. [Device placement remains unconfirmed](Performance.md).

```sh
hf download AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML \
  --revision v0.1.0 --include 'ane/ANE64.mlmodelc/*' --include 'ane/ANE128.mlmodelc/*' \
  --local-dir "$M/coreml"
ln -s coreml/ane "$M/fast"
```

Reference conditioning needs the encoder, even with the fast decoder.

```sh
hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML --revision v0.1.0 \
  --include 'fp16/dacvae_encode_stats.mlmodelc/*' --local-dir "$M/coreml"
ln -s coreml/fp16 "$M/reference"
```

## Voices

- Use `--voice` for a voice caption and `--style` for the delivery. A caption and a reference recording are mutually exclusive.
- Register a recording with `--reference studio=/absolute/recording.wav`, then choose `--ref studio` or `"reference":"studio"`. Input must be non-silent, mono or stereo, 48 kHz, 40 ms to 30 seconds. Obtain consent for the recording and its intended use.
- Register a PEFT directory with `--adapter role=/absolute/role`. Choose `--lora role` or `"adapter":"role"`. It must contain `adapter_config.json` and `adapter_model.safetensors`. Plain linear A/B pairs use uniform rank and `alpha/r` scaling. A complete `duration_predictor` under `modules_to_save` is supported. DoRA, rsLoRA, rank patterns, extra biases and quantized base weights are unsupported.
- The sampler accumulates LoRA deltas in FP32 and converts back to the checkpoint dtype. Switching starts from the original handles. Use a line without an adapter or inherited adapter to return to the base model.

## Reuse and identity

Use immutable assets while a service is running. Restart to change the registered files. Set `--model-revision`, `--tokenizer-revision`, `--decoder-revision` and `--encoder-revision` for custom assets. The tokenizer defaults to the model revision. Default directory names assume the versions above. Explicit model and codec paths default to `local`. The engine never hashes base-model weights. See [job compatibility](Jobs.md#versioning-and-recovery) for the treatment of adapters and recordings.

Encoded reference features live in memory by default. Set `--reference-cache DIR` only for a private directory if you want reuse across launches. The cache stores speaker-sensitive features under `dacvae-v1/`, keyed by recording content, encoder revision and normalization settings. Keep it private and remove it when revoking a voice. The speaker network is recomputed for each adapter.

Model and codec rights are separate from the code. Follow the [model author's restrictions](https://huggingface.co/Aratako/Irodori-TTS-v5-Small#-license--ethical-restrictions). This port does not apply SilentCipher watermarking. Identify generated speech as synthetic when sharing it.
