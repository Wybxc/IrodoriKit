# Comparing the v5 implementations

[Performance overview](README.md) · [v4.1 vs PyTorch](V4.md#comparison-with-pytorch-mps) · [Current model compatibility](../Models/Compatibility.md)

## Upstream PyTorch on Apple Silicon

On the original 40-step RF model, IrodoriKit rendered the six-line script **1.45× as fast** as upstream with FP32 generator weights. Loading the same checkpoint in FP16 increased the ratio to **3.33×**.

Times are medians. Each speedup divides the PyTorch time by the IrodoriKit time for the same generator and workload. Script real-time factor (RTF) is elapsed time divided by 26 seconds. Lower is faster.

| Generator | Runtime | 4 s line | Speedup | 26 s script | Speedup | Script RTF |
|---|---|---:|---:|---:|---:|---:|
| RF · 40 steps | PyTorch FP32 | 1.552 s | 1.00× | 7.994 s | 1.00× | 0.307 |
| RF · 40 steps | IrodoriKit FP32 | 0.998 s | 1.55× | 5.502 s | 1.45× | 0.212 |
| RF · 40 steps | IrodoriKit FP16 | 0.492 s | 3.16× | 2.400 s | 3.33× | 0.092 |
| MF · 4 steps | PyTorch FP32 | 0.417 s | 1.00× | 2.276 s | 1.00× | 0.088 |
| MF · 4 steps | IrodoriKit FP32 | 0.202 s | 2.07× | 0.835 s | 2.73× | 0.032 |
| MF · 4 steps | IrodoriKit FP16 | 0.160 s | 2.61× | 0.867 s | 2.62× | 0.033 |

**MeanFlow spends much of its time decoding.** For the single line, the median decode stage took 285 ms in PyTorch and 120 ms in IrodoriKit with FP32 generator weights. Switching IrodoriKit to FP16 reduced single-line latency, but the six-line runs overlapped in range (0.830–0.869 s for FP32 and 0.797–0.878 s for FP16). Three trials give little evidence of a consistent batch advantage for either precision.

To isolate scheduling within IrodoriKit, compare serial and pipeline times at a fixed precision. For the FP32 six-line script, serial medians were 6.186 s for RF and 1.214 s for MF. The pipeline reduced these to 5.502 s and 0.835 s respectively.

### What the comparison measures

We rendered the [first Japanese line and the complete six-line script](../../Benchmarks/workloads/lines.json) on one M5 Pro running macOS 27.3. Both runtimes read the same original FP32 [RF and MeanFlow checkpoints](../Models/Compatibility.md#generators) with their matching tokenizer. We used fixed durations, the same seeds, one candidate per line, no reference, captions or LoRA, and no watermark or tail trimming. Different random number generators can produce different waveforms at the same seed.

- [Upstream Irodori-TTS at 7f0f5ff](https://github.com/Aratako/Irodori-TTS/blob/7f0f5ff6230574677b7cdfe6152fce781a02e3f4/irodori_tts/inference_runtime.py#L579) ran unmodified on PyTorch 2.10.0 with both the model and DACVAE on MPS. We used one `synthesize_batch` call per workload, including all six lines together. The sampler batches requests and the [MPS path decodes them in order](https://github.com/Aratako/Irodori-TTS/blob/7f0f5ff6230574677b7cdfe6152fce781a02e3f4/irodori_tts/inference_runtime.py#L1344-L1357).
- [IrodoriKit at 0b87f69](https://github.com/Wybxc/IrodoriKit/commit/0b87f69) used a Release build with MLX Swift 0.33.0 and the standard [Core ML FP16 decoder](../Models/Compatibility.md#decoders-and-reference-encoder). We report the schedules selected by auto, serial for a single line and pipelined for the script. Each line is sampled separately and decoding can overlap the next line.
- Precision labels refer to the **generator**. The [upstream runtime limits precision on MPS to FP32](https://github.com/Aratako/Irodori-TTS/blob/7f0f5ff6230574677b7cdfe6152fce781a02e3f4/irodori_tts/devices.py#L80-L87). Even with matching FP32 generators the decoders differ, so these ratios cover the whole runtime. The FP16 rows also include the benefit of casting generator weights.

Timing starts with requests in memory and ends with complete 48 kHz mono waveforms in CPU memory. We synchronized MPS before and after each call. We excluded the first run of each workload, model loading and WAV writes, then took the median of three trials. Runtimes ran separately, so background load and thermal conditions could vary. The results describe this Mac and these prompts. They do not measure speech quality or CUDA performance.

[All measured trials](../../Benchmarks/Results/pytorch-m5-pro.csv) · [Reproduction instructions](../../Benchmarks/README.md#compare-with-upstream-pytorch-on-mps) · [PDD and fast decoder results](Distilled.md)

## Checkpoint choice matters

| Project | Model and generation | Audio path |
|---|---|---|
| [Aratako PyTorch](#upstream-pytorch-on-apple-silicon) | Original RF and MeanFlow in this comparison | PyTorch MPS, 48 kHz DACVAE |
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
