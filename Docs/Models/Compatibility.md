# Compatibility matrix

Check the **speech generator**, **audio decoder** and any **adapter** separately. IrodoriKit targets Apple Silicon on macOS 15 or later. Version 0.6.0 supports v5 Small rectified flow (RF, 40 steps), PDD4, PDD2 and MeanFlow.

## Generators

| Input | Support | What to supply |
|---|---|---|
| [Original v5 Small FP32](https://huggingface.co/Aratako/Irodori-TTS-v5-Small/tree/041d283300abd513046421c706165700e0b2c1dd) | Supported | Upstream safetensors export and tokenizer |
| [MLX FP16](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16/tree/9979d5f4ee39f402815b32dd55e334a848c206bb) | Supported | `model.safetensors`, adjacent `config.json` and tokenizer |
| Compatible v5 Small RF fine-tune | Supported | Complete inference export with matching settings and vocabulary |
| BF16 floating-point export | Conditional | Choose FP16 or FP32 at load time. Tested with a locally generated BF16 variant |
| [DeNA PDD4](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step/tree/a18e2a2f21398e3b870af86110804d551a6d216c) | 4 steps | Full export with 128 output channels and tokenizer |
| [DeNA PDD2](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step/tree/13233a00063cfd5fd7b8252fcc9a489771fba70e) | 2 steps | Full export with 64 output channels and tokenizer |
| [Aratako MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF/tree/c11b228953b63bd2d6eaaa214045988ed954c42e) | 4 steps | Export with interval conditioning and tokenizer. Omit `voice`, including in presets |
| Quantized checkpoint | Unsupported | Requires a quantization-aware runtime |
| Training state, optimizer, PyTorch pickle or adapter alone | Unsupported as a generator | Supply a complete floating-point inference checkpoint |

**The MF distribution also contains reusable audio codecs.** Selecting its decoder leaves the RF speech generator and sampler unchanged.

### v4.1 Small

[Run a v4.1 checkpoint](Setup.md#run-v41-small) with the same decoder as v5. All four upstream exports support FP32 and in-memory FP16. An FP16 file with matching metadata also loads directly.

| Upstream checkpoint | Default steps | FP16 option |
|---|---:|---|
| [RF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small/tree/2b28324dc263ed5e6638b3cf3dd94c82ead07b4b) | 40 | `--dtype fp16` or [MLX export](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-fp16/tree/8be8d91091380115f1ac77aeb6604ed588d05372) |
| [MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF/tree/ccc78f5d480b6e51b69b2d5042a14c4da04fea6e) | 4 | `--dtype fp16` or [MLX export](https://huggingface.co/mlx-community/Irodori-TTS-v4.1-Small-MF-fp16/tree/db0263236d010d4beb6ca67c529f410a6f71d755) |
| [PDD4](https://huggingface.co/dena-ai/Irodori-TTS-v4.1-Small-PDD-4step/tree/9bde6eee37bb859446b5d8c6e1b1865b56b9df56) | 4 | `--dtype fp16` |
| [PDD2](https://huggingface.co/dena-ai/Irodori-TTS-v4.1-Small-PDD-2step/tree/6262e32e3ac7f4218c4b95cbaa1029eaf086afa1) | 2 | `--dtype fp16` |

Inspection reports `profile.family` as `4`. On main, both families accept [one or more 48 kHz recordings](../Reference/Voices.md#choose-a-speaker-source) up to 120 seconds combined, or a matching Speaker Inversion file. Only v5 has a prefix encoder for continuation. The 0.6.0 release accepts a single 40 ms to 30 s recording. The layout alone cannot establish a minor release. See the [v4.1 Small checks](../Performance/V4.md) for measured coverage. Use a matching v4.1 adapter and tokenizer. All four variants accept `caption`, including MF. Quantized exports remain unsupported.

### Checkpoint layout

- A directory selects `model.safetensors`. A file path selects that exact `.safetensors` export. Supply the full state in one file.
- Upstream metadata includes `config_json`. The encoder configuration comes from `text_encoder_config_json`, a nested `text_encoder_config` or a matching `text_encoder_config.json` alongside the file. A neighboring MLX `config.json` is used only for a checkpoint without `config_json`.
- The tokenizer needs `tokenizer.json` and `tokenizer_config.json`. Lookup tries an explicit directory first, otherwise `tokenizer/` beside the checkpoint and then one directory up. The vocabulary must match the checkpoint, including control tokens.
- Repository names and revision strings do not determine compatibility. The loader checks the config and weights. The [custom model guide](CustomModels.md) covers individual files, model revisions and diagnostics.

### Precision

| On disk | Default | Explicit runtime choice |
|---|---|---|
| FP16 | FP16 | FP16 or FP32 |
| FP32 | FP32 | FP16 or FP32 |
| BF16 | Requires an explicit choice | FP16 or FP32 |

The [CLI](../CLI/Reference.md#model-selection) uses `--model-id` to select a named checkpoint. `--dtype` and Swift `EngineOptions.dtype` select the floating-point weight type in memory. The integer duration table stays integer. Sensitive operations such as normalization and LoRA accumulation can still use FP32. Widening FP16 cannot restore lost precision. See [how to check both types](CustomModels.md#choose-runtime-precision).

## Decoders and reference encoder

| Component | Audio | Accepted local source |
|---|---|---|
| [Standard DACVAE](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16) | 48 kHz mono output | Snapshot root, `fp16/` or prepared graph directory |
| [Fast Decoder](https://huggingface.co/AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML/tree/v0.1.0/ane) | 24 kHz mono output | Snapshot root, `ane/` or a directory containing `ANE64.mlmodelc` and `ANE128.mlmodelc` |
| [Reference encoder](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML/tree/v0.1.0/fp16/dacvae_encode_stats.mlmodelc) | 48 kHz mono or stereo input | Snapshot root, `fp16/`, prepared directory or `dacvae_encode_stats.mlmodelc` |

[Official DACVAE 1.0.0](https://huggingface.co/wybxc/IrodoriKit-DACVAE-CoreML/tree/v1.0.0) includes the graphs below and a 576-wide window. The manifest records FP16 stages after the FP32 input stage. Verified on M4 (26.7.3), M5 Pro (27.3) and a [macOS 15.8.3 VM](https://github.com/Wybxc/IrodoriKit/actions/runs/51611411382). The target is macOS 15, with no separate 15.0 result.

The upstream standard decoder uses the compiled graphs `decoder_stage_0`, `decoder-stage1`, `decoder_stage_2_2d_fixed_w128`, `decoder_stage_2_2d_fixed_w768` and `decoder_stage_3_2d_fixed_w1536`. The upstream 768-wide graph can share weights with the 128-wide graph. Both direct loading and local preparation handle this layout. Keep the entire selected graph folders, including their weights.

The [optimized directory](Setup.md#get-the-standard-decoder) adds `decoder_stage_3_2d_fixed_w576.mlmodelc`. The standard decoder automatically uses it for the Neural Engine path when present. Keep the 1536 graph for the optional GPU path. The five-graph layout still works and uses width 1536 on both paths.

Fast decoding includes an inverse FFT. On tested M4 and M5 Pro systems Core ML returned complete audio while reporting an ANE compilation error. [Actual placement remains unconfirmed](../Performance/Pipeline.md). Check output frames and the process exit status.

## Adapters

| [PEFT](https://huggingface.co/docs/peft/developer_guides/checkpoint) format | Support |
|---|---|
| Linear LoRA A/B pairs with one rank and `alpha/r` scaling | Supported for FP16, FP32 or BF16 adapter tensors |
| One named adapter slot, such as `lora_A.default.weight` | Supported |
| Full saved `duration_predictor` through `modules_to_save` | Supported with all matching tensors, including wrapped exports |
| Multiple named slots in one export, missing partners, duplicate targets or shape mismatches | Unsupported |
| DoRA, rsLoRA, layer-specific rank or alpha, trained biases or fan-in/fan-out layout | Unsupported |

An RF adapter can transfer if all targets and shapes match. An RF `out_proj` update has 32 output rows and cannot be applied to PDD's larger projection. The loader rejects mismatched pairs. A successful merge does not guarantee the same voice. See [six-adapter measurements](../Performance/Distilled.md#voice-transfer).

A registered adapter directory must contain `adapter_config.json` and `adapter_model.safetensors`. [Try an adapter](CustomModels.md#load-a-peft-adapter) or see [how voices combine](../Reference/Voices.md).

## Model terms

The code license does not grant rights to redistribute weights or recordings. Review the linked model cards and the [upstream usage restrictions](https://huggingface.co/Aratako/Irodori-TTS-v5-Small#-license--ethical-restrictions). This port does not apply SilentCipher watermarking. Identify shared output as synthetic speech.

[Get the files](Setup.md) · [Compare implementations](../Performance/Comparison.md) · [Documentation](../README.md)
