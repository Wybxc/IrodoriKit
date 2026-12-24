# Comparing the v5 implementations

[Performance overview](README.md) · [Current model compatibility](../Models/Compatibility.md)

## Checkpoint choice matters

| Project | Model and generation | Audio path |
|---|---|---|
| [Corvelis Core ML](https://github.com/Corvelis/irodori-tts-coreml/tree/f888fd0afcb7f0d46a9c585a9e35f7c4e0e03475) | Small MF in FP16 or INT8, four steps. DeNA PDD2, two steps. | Core ML, 48 kHz or a 24 kHz Fast Decoder |
| [Wybxc's MLX port](https://github.com/Wybxc/mlx-audio-swift/blob/696723e70cf37f7f18c7cec796c6b05f6ccd03c9/Sources/MLXAudioTTS/Models/IrodoriTTS/README.md) | Original v5 Small or its FP16 conversion, 40 steps with classifier-free guidance. Also supports Small MF. | MLX DACVAE, 48 kHz |
| IrodoriKit [original-model comparison](#m5-pro-comparison-on-the-original-model) | Original v5 Small or its FP16 conversion, 40 steps with classifier-free guidance. Optional PEFT LoRA. | MLX sampling, Core ML 48 kHz decoder or 24 kHz Fast Decoder |

See [distilled measurements](Distilled.md) for newer IrodoriKit builds that also run PDD4, PDD2 and MeanFlow.

A four-step [Small MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) checkpoint has a different sampler from the [original Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small). The FP16 label alone does not establish equivalent workloads. The original supports voice descriptions in addition to references and style. The MLX port also exposes continuation. IrodoriKit's first release focuses on complete, independent utterances and adapter switching.

Porting the original sampler to Core ML looks feasible in principle. It would require a matching conditional model, the original schedule and guidance, and a strategy for sequence lengths and adapter weights. The shared codec is only the last step. A speed prediction for a complete port would require matched models, branch counts, device placement and timing on the same hardware. Distilled-model RTF numbers cannot answer that question.

## M5 Pro comparison on the original model

This section compares the historical [MLX port at 696723e](https://github.com/Wybxc/mlx-audio-swift/blob/696723e70cf37f7f18c7cec796c6b05f6ccd03c9/Sources/MLXAudioTTS/Models/IrodoriTTS/README.md) and [IrodoriKit at aaf2da5](https://github.com/Wybxc/IrodoriKit/commit/aaf2da5be13c4240d2b313a4c267178d449b11c8). See the `main` and `fp32` rows in the [paired times](../../Benchmarks/Results/paired-times.csv).

A separate local harness called the MLX port's `fromModelDirectory` once and then `generateV5` for each of [six lines](../../Benchmarks/workloads/lines.json). Both implementations used the same weights for each precision, fixed seeds and lengths, 26 seconds of audio, 40 flow steps, 48 kHz output, MLX Swift 0.33.0, and `MLX_ENABLE_TF32=0`. No LoRA, caption or reference recording was used. All times exclude loading, the warm-up batch and file writes.

| Weight precision | External MLX port, serial s | IrodoriKit serial s | IrodoriKit pipeline s |
|---|---:|---:|---:|
| FP16 | 13.380 | 3.141 | 2.722 |
| FP32 | 13.079 | 8.739 | 7.984 |

The external port's three warm batch times were 12.579, 13.134 and 14.426 seconds with FP16 weights and 12.491, 13.577 and 13.169 seconds with FP32 weights. The IrodoriKit means cover ten paired trials for FP16 and four for FP32. These were separate sessions on a shared Mac with different build instrumentation. Treat this comparison as descriptive. The [paired schedule benchmark](Pipeline.md) isolates the scheduling change within IrodoriKit much more closely.

Several things changed at once. The MLX branch feeds FP32 state into the DiT, which promotes FP16 projections. IrodoriKit keeps DiT projections in the checkpoint dtype, batches timestep conditioning, reuses masks and rotary tables, and submits one step ahead. It also uses a different decoder implementation. The gap between projects combines these effects and system load.

## Output comparison

The final CLI rendered the same six lines as 48 kHz mono PCM16. The matching MLX branch returned floating-point samples. For each line, we compared aligned waveforms of exactly equal length, without time warping, at the same checkpoint precision. The spectral comparison used 40 ms Hann windows, a 10 ms hop, and the square root of summed FFT power in logarithmically spaced bands below 20 kHz. Entries are means of the six individual cosine similarities.

| Precision | Waveform | Band magnitude | Lowest waveform |
|---|---:|---:|---:|
| FP16 | 0.97736 | 0.99516 | 0.93757 |
| FP32 | 0.99932 | 0.99965 | 0.99904 |

FP32 followed the reference more closely in this small sample. These metrics compare numerical agreement. They cannot establish perceived quality, intelligibility, voice identity, or the quality of a different checkpoint. Corvelis MF and PDD2 were outside the matched original-model experiment.

## FP16 and FP32 on the same spoken line

The [0.2.0 arm64 release](https://github.com/Wybxc/IrodoriKit/releases/tag/v0.2.0) rendered the same three requests on one M5 Pro with each checkpoint and both decoders. These are three readings of the same sentence at seed 42. The adapted voice uses a local rank-9 LoRA fitted to one FP16 caption pair. All 12 outputs use the model's duration prediction. The 48 kHz batches used the automatic pipeline and the 24 kHz batches ran serially.

| Voice | Duration | FP16 vs FP32 waveform cosine at 48 kHz | FP16 vs FP32 waveform cosine at 24 kHz |
|---|---:|---:|---:|
| Default | 3.68 s | 0.99997 | 0.99993 |
| Voice description | 3.72 s | 0.99451 | 0.99486 |
| Same description and LoRA | 3.64 s | 0.99997 | 0.99993 |

Each value is the dot product of the two signed PCM16 sample arrays divided by the product of their Euclidean norms, using the complete WAVs with no shift, resampling or gain adjustment. Durations agreed for each voice. No sample reached either PCM16 limit. For a separate transcription check, we resampled to 16 kHz mono and ran whisper.cpp with `ggml-large-v3-turbo-q5_0` in Japanese. All twelve transcripts matched the sentence after ignoring final punctuation. Repeating one sentence cannot establish a general recognition error rate or a listener preference.
