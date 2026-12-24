# How much does pipelining help?

[Performance overview](README.md) · [GPU and ANE decoder splits](Decoder.md) · [Scheduling internals](../Internals/Scheduling.md)

**Two ready lines were enough to reduce total time on both Macs.** These are paired measurements of 40-step Irodori v5 Small. The two schedules use identical model code. Each item produces a full waveform. A batch is an ordered stream of independent requests. These historical runs sampled one utterance at a time. See [current grouping](../Internals/Scheduling.md#which-lines-share-a-tensor) for the newer RF pipeline.

- One request has no preceding decoder to overlap. Use the single-request API for interactive prompts.
- Feed available lines to the same batch. Waiting for a full queue adds latency outside the timings below.
- The standard 48 kHz decoder has enough work to overlap. With the lightweight 24 kHz decoder the opportunity is much smaller. Choose the codec based on output needs.
- Power measurements cover the whole chip. The same Mac can give substantially different results under different workloads.

[Per-pair times](../../Benchmarks/Results/paired-times.csv) · [Stage and power means](../../Benchmarks/Results/stage-means.csv) · [Decoder routing trials](../../Benchmarks/Results/decoder-routing.csv) · [Reproduction instructions](../../Benchmarks/README.md)

## Sampling two RF lines together

The [current scheduler](../Internals/Scheduling.md#which-lines-share-a-tensor) trades some time to first audio for script throughput. On one M5 Pro the six-line RF pipeline finished **34% sooner**, while the first waveform arrived **111 ms later**. For an interactive sequence where first audio matters, try `--micro-batch 1`. Single-line synthesis still starts immediately.

| Build | RF serial | RF pipeline | RF first clip in pipeline | MF pipeline |
|---|---:|---:|---:|---:|
| [Base](https://github.com/Wybxc/IrodoriKit/commit/8d780dd) | 3.052 s | 2.584 s | 504 ms | 0.789 s |
| [Group compatible rows](https://github.com/Wybxc/IrodoriKit/commit/7c577a6) | 3.088 s | 2.010 s | 699 ms | 0.826 s |
| [Add MLX fusion](https://github.com/Wybxc/IrodoriKit/commit/77a1913) | 2.854 s | 1.789 s | 653 ms | 0.817 s |
| [Final decoder](https://github.com/Wybxc/IrodoriKit/commit/04afddf) | 2.731 s | 1.702 s | 614 ms | 0.821 s |

[Warm trials](../../Benchmarks/Results/micro-batch-m5-pro.csv) used the [same six lines](../../Benchmarks/workloads/lines.json), 26 seconds total, FP32 exports loaded as FP16, standard 48 kHz decoding, no adapters or captions. Run [the benchmark](../../Benchmarks/README.md) with `--model "bench=$MODEL" --dtype fp16 --codec "$CODEC" --pairs 3`. Each cell is a median. Serial and pipeline alternated within each build. Builds ran separately, so the differences also include system load. The intermediate builds correspond to the inference code at the linked commits. The base and final builds were measured in a second session.

The script uses 100 and 125 latent frames. Neither length triggers the narrow tail path. The final MF pipeline was 4% slower than baseline here. There is no evidence of an MF throughput improvement on this script. MF keeps one sampler row by default.

### Waveform checks

A separate fixed-seed MCP run compared base and final FP16 builds on four lines per generator with standard decoding. The first two used fixed lengths. The other two included delivery cues, style captions and predicted durations. All 16 waveform lengths matched. The lowest per-generator PCM cosine similarities were 0.9987 for RF, 0.9995 for MF, 0.9854 for PDD4 and 0.9983 for PDD2. These comparisons can detect large output changes but cannot establish perceptual equivalence. The real-model tests also compare grouped and independent sampling on two different lengths and captions with an optional LoRA.

### Standard decoder windows

The second stage used to run a full 768-wide graph even for a short remainder. When at most 354 positions remain after a wide pass, up to three 128-wide predictions with context on both sides can finish the clip. The first use can pay for loading an extra graph. Subsequent predictions reuse input buffers and feature providers.

We alternated old and new decoders in one process, warming each length once and measuring six pairs per length. The input was a flat sequence of 32-channel Float values, `sin(0.1 * index)`, reshaped to the indicated frame count. Timings cover the entire decoder. The percentage is the median of the paired reductions.

| Frames | Original median | New median | Reduction |
|---:|---:|---:|---:|
| 65 | 101.4 ms | 83.3 ms | 17.0% |
| 80 | 106.6 ms | 93.6 ms | 11.8% |
| 128 | 162.1 ms | 147.9 ms | 8.5% |
| 150 | 171.6 ms | 162.1 ms | 5.9% |
| 200 | 230.0 ms | 216.4 ms | 6.3% |

In [all 48 pairs](../../Benchmarks/Results/decoder-tail-m5-pro.csv), output lengths matched. Maximum absolute sample difference was 0.000367 or less. Control lengths 100, 125 and 300 gave identical samples and no consistent speedup. These synthetic checks cover tiling and timing. They do not measure listener preference.

## Release build check

A separate M5 Pro session used the v0.2.0 Release configuration with coverage disabled, the six-line FP16 workload, 48 kHz decoding, no adapter or reference, and six alternating pairs after warm-up. The [individual trials](../../Benchmarks/Results/release-m5-pro.csv) include 100 ms macmon readings summarized per trial. Wall time excludes loading and output serialization.

| Mean per batch | Serial | Pipeline |
|---|---:|---:|
| Time to produce 26 s | 2.839 s | 2.286 s |
| RTF | 0.109 | 0.088 |
| First complete waveform | 456 ms | 476 ms |
| Chip power | 47.51 W | 58.10 W |
| Chip energy per second of audio | 5.19 J | 5.11 J |

The pipeline won all six pairs. The median paired reduction was 18.05%. The mean MLX interval grew by 79.5 ms, yet batch time fell by 552.9 ms. Average whole-chip power rose while energy per audio second changed little. These observations do not isolate a power limit, cache effect or other system load. Keep this run separate from the earlier two-machine study below. Background activity and thermal conditions vary between sessions.

## Three-line dialogue with a voice change

We ran three lines of Japanese dialogue on an M5 Pro using the v0.2.0 Release build. The first and third lines use the same caption. The middle line adds a local rank-9 LoRA on the caption projector. Each line uses its own seed and style. The duration predictor produced 10.88 seconds in total before inserting any pauses. Each configuration ran a warm-up followed by eight alternating pairs. These measurements include adapter changes, sampling and decoding. They exclude file output and job management.

| Precision and decoder | Mean batch s, serial → pipeline | Median paired reduction | Pipeline wins | Mean chip J/audio s, serial → pipeline |
|---|---:|---:|---:|---:|
| FP16 · 48 kHz | 2.487 → 2.106 | 15.86% | 8/8 | 7.13 → 5.97 |
| FP16 · 24 kHz | 1.954 → 1.909 | 1.53% | 5/8 | 5.10 → 5.23 |
| FP32 · 48 kHz | 5.777 → 5.565 | 9.61% | 7/8 | 14.05 → 13.46 |
| FP32 · 24 kHz | 7.289 → 8.086 | 6.38% | 6/8 | 16.24 → 17.86 |

**Where overlap helps.** The median time spent decoding the first two lines in serial FP16 was 499 ms at 48 kHz and just 12 ms at 24 kHz. Only those two decodes can overlap later sampling. At 48 kHz, time to the first waveform rose from 814 to 855 ms on average while the batch finished 381 ms sooner. The 24 kHz path had little decoding time to hide.

**Why the mean can reverse.** This session had substantial timing variation. For FP32 at 24 kHz, pair 3 took 13.20 s serial and 4.67 s pipelined. Pair 5 took 6.56 s serial and 22.47 s pipelined. The MLX intervals account for 22.38 s of that slow trial. Serial FP32 decoding of the first two lines took a median of only 13 ms at 24 kHz. Treat the large swings as unresolved variability. The measurements do not establish a cause or a reliable speedup for Fast Decoder.

[All 64 trials](../../Benchmarks/Results/dialogue-m5-pro.csv) include those outliers. The four configurations ran consecutively in table order, with 100 ms system-wide power sampling. Compare schedules within pairs. Differences between rows also include changes in system load, clock rates and thermal state. This one-layer example does not establish switching costs for larger adapters.

[Measure your own voice changes](../../Benchmarks/README.md#measure-a-voice-change)

## Scaling with queue depth

In the [1416552 size sweep](https://github.com/Wybxc/IrodoriKit/commit/141655211bd8523baa18f8fda85c9b4af2e8dab1), each line is the same fixed four-second utterance with FP16 and the 48 kHz decoder. One resident engine ran six alternating pairs for each size, rotating the size order each round. Each entry with an arrow is the mean for **serial → pipeline**. Savings are the median of individual paired reductions, computed as 100 × (1 − pipeline / serial). A negative number means a slowdown. A win means a lower batch time. The single-item row measures ordinary timing variation.

| Chip | Lines | Batch s | Savings | Wins | First waveform ms | Chip J/audio s |
|---|---:|---:|---:|---:|---:|---:|
| M4 | 1 | 1.658 → 1.660 | -0.04% | 3/6 | 1658 → 1660 | 6.82 → 6.73 |
| M4 | 2 | 3.330 → 3.172 | +4.8% | 6/6 | 1668 → 1685 | 6.85 → 6.74 |
| M4 | 4 | 6.653 → 6.154 | +7.3% | 6/6 | 1669 → 1684 | 6.82 → 6.80 |
| M4 | 8 | 13.338 → 12.140 | +9.2% | 6/6 | 1671 → 1682 | 6.87 → 6.77 |
| M4 | 16 | 26.824 → 24.321 | +9.5% | 6/6 | 1673 → 1702 | 6.79 → 6.65 |
| M5 Pro | 1 | 0.508 → 0.501 | +0.7% | 4/6 | 508 → 501 | 4.14 → 4.24 |
| M5 Pro | 2 | 1.018 → 0.892 | +13.0% | 6/6 | 510 → 514 | 4.31 → 3.96 |
| M5 Pro | 4 | 2.068 → 1.765 | +14.5% | 6/6 | 538 → 537 | 4.23 → 3.95 |
| M5 Pro | 8 | 4.110 → 3.567 | +13.7% | 5/6 | 539 → 540 | 4.00 → 3.69 |
| M5 Pro | 16 | 8.427 → 6.936 | +15.8% | 6/6 | 526 → 548 | 4.10 → 3.40 |

For two ready lines the mean batch savings were 158 ms on the M4 and 125 ms on the M5 Pro. The first waveform arrived 17 ms and 4 ms later respectively. The M4 gained only 0.3 percentage points going from 8 to 16 items. The M5 Pro was already within 1.3 percentage points of the 16-item result at 4 items. These measurements give little incentive to hold work for a specific batch size.

For equal-length clips, let C be CPU preparation time, G MLX time and D decode time. Serial execution takes N × (C + G + D). An ideal pipeline with unchanged stage durations takes C + G + D + (N − 1) × max(C, G, D). Two items capture half the steady-state fraction of time saved, four capture three quarters and eight capture seven eighths. Real devices change clock rates and compete for resources, so the measured reductions can move in either direction.

## Two lines with different lengths

The same [short and long utterances](../../Benchmarks/workloads/short-long.json) also ran in the [opposite order](../../Benchmarks/workloads/long-short.json) with FP16 and the standard decoder. Both orders produce eight seconds of audio. In each batch only the first decode can overlap the next MLX pass. Each order had its own warm-up and ten alternating serial/pipeline pairs.

| Chip | Seconds in order | Batch s | Savings | Wins | First waveform ms | Chip J/audio s |
|---|---|---:|---:|---:|---:|---:|
| M4 | 1.5 then 6.5 | 3.171 → 3.140 | +1.0% | 9/10 | 775 → 787 | 7.19 → 7.08 |
| M5 Pro | 1.5 then 6.5 | 0.950 → 0.870 | +6.5% | 10/10 | 295 → 300 | 5.80 → 5.77 |
| M4 | 6.5 then 1.5 | 3.330 → 3.088 | +7.0% | 10/10 | 2521 → 2542 | 6.82 → 6.75 |
| M5 Pro | 6.5 then 1.5 | 0.987 → 0.779 | +22.8% | 10/10 | 670 → 710 | 6.92 → 6.33 |

On the M4, the first decode took 66 ms in the short-first serial run and 282 ms in the long-first serial run. In the short-first pipeline the final decode grew by 48 ms, leaving a mean net saving of only 31 ms across the batch. On the M5 Pro the short first line left 55 ms of serial decoding available for overlap. With the long line first, that figure grew to 228 ms. The two orders ran in different sessions, so compare each pipeline to its own serial control. The engine keeps the requested order.

## Separate runs with different workloads

The [six-line set](../../Benchmarks/workloads/lines.json) totals 26 seconds of speech. The [two-line set](../../Benchmarks/workloads/twins.json) repeats the first four-second line twice. The two-line measurements here and the size sweep above use separate sessions. Differences between sessions are useful context for small samples.

| Chip | Checkpoint, codec, lines | Batch s | Savings | Wins | First waveform ms | Chip J/audio s |
|---|---|---:|---:|---:|---:|---:|
| M4 | FP16 · 48 kHz · 6 | 10.209 → 9.258 | +9.5% | 10/10 | 1667 → 1685 | 6.45 → 6.38 |
| M5 Pro | FP16 · 48 kHz · 6 | 3.141 → 2.722 | +13.1% | 10/10 | 528 → 526 | 4.58 → 3.93 |
| M4 | FP16 · 48 kHz · 2 | 3.365 → 3.216 | +4.3% | 12/12 | 1680 → 1702 | 6.72 → 6.64 |
| M5 Pro | FP16 · 48 kHz · 2 | 1.252 → 1.215 | +5.7% | 8/12 | 627 → 751 | 4.50 → 4.38 |
| M4 | FP16 · 24 kHz · 6 | 9.198 → 9.189 | +0.4% | 5/6 | 1513 → 1511 | 5.91 → 5.87 |
| M5 Pro | FP16 · 24 kHz · 6 | 2.937 → 3.060 | -5.5% | 1/6 | 534 → 472 | 2.78 → 3.05 |
| M5 Pro | FP32 · 48 kHz · 6 | 8.739 → 7.984 | +8.8% | 3/4 | 1420 → 1342 | 8.00 → 7.35 |

The M4 repeated the two-line result in all twelve pairs. On the M5 Pro the twelve-pair run was less stable. The pipeline won eight pairs while the first waveform took an extra 124 ms on average. The 24 kHz decoder left only 45 ms on the M4 and 22 ms on the M5 Pro available to overlap across five decodes of the six-line workload.

## Accounting for overlap

The first five decodes of a six-line serial batch are the main opportunity for overlap. The last decode still has to finish. The table uses host intervals in milliseconds. The MLX interval includes conditioning, duration, sampling, dispatch and synchronization.

| Chip | Earlier decodes in serial | Overlap observed in pipeline | Total MLX time | Final decode | Net wall time saved |
|---|---:|---:|---:|---:|---:|
| M4 | 978 | 1132 | 9050 → 9071 | 180 → 187 | 951 |
| M5 Pro | 773 | 899 | 2215 → 2549 | 151 → 173 | 419 |

On the M5 Pro, the pipeline removed 774 ms of uncovered work. MLX took 333 ms longer, and the last decode took 22 ms longer. The net saving was 419 ms. The host observed 899 ms of simultaneous stage activity. Counting all of that overlap as saved time would overstate the result.

On the M4, MLX took only 21 ms longer and the final decode took 7 ms longer. Removing 979 ms of uncovered work saved 951 ms overall. This comes close to the 978 ms of earlier serial decoding.

## What could explain longer stage times?

The two-line and six-line runs below use FP16 and the standard codec. The MHz readings and activity ratios are system-wide averages. GPU readings cover the MLX intervals only. P-core clocks cover the entire trial.

| Chip | Lines | Chip W | P-core MHz | GPU MHz | GPU active % | Total MLX ms |
|---|---:|---:|---:|---:|---:|---:|
| M4 | 2 | 16.0 → 16.5 | 3995 → 3126 | 1460 → 1466 | 95.1 → 97.8 | 3009 → 3003 |
| M5 Pro | 2 | 28.7 → 29.1 | 2020 → 1756 | 1399 → 1342 | 92.1 → 94.3 | 814 → 925 |
| M4 | 6 | 16.4 → 17.9 | 3927 → 3293 | 1477 → 1490 | 96.1 → 99.2 | 9050 → 9071 |
| M5 Pro | 6 | 38.4 → 38.6 | 3570 → 3367 | 1506 → 1275 | 91.7 → 98.4 | 2215 → 2549 |

- **Device placement.** [MLComputePlan](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode) assigns the first standard decoder graph to the CPU. In stage 1 (f64) and stage 2 (w768) one transposed convolution per graph prefers the CPU. On the M5 Pro its estimated relative weight was 0.900 and 0.861 within each graph. On the M4, six operations in each of those graphs preferred the CPU, with combined relative weights of 0.925 and 0.905. These are compile-time cost estimates. All 97 assigned operations in stage 3 prefer the Neural Engine on both machines.
- **Fast Decoder placement.** On the M4, the ANE128 inspection reported a preferred Neural Engine placement and a compilation failure. The M5 Pro also logged MILCompilerForANE failures during a later Fast Decoder integration test. Both machines returned full waveforms. Actual ANE execution of this graph remains unconfirmed. The original M4 fast log contained a trailing Core ML diagnostic. Analysis used all 13 JSON records after separating that diagnostic. After [isolating command output](https://github.com/Wybxc/IrodoriKit/commit/6e73e03), a fresh benchmark pair, a 1.5-second CLI render and a full MCP smoke test on the same M4 all produced parseable stdout. The diagnostic still appeared on stderr.
- **CPU work.** A separate M5 Pro decoder-only probe alternated four- and five-second latents, with 12 warm measurements for the standard configuration. The four graphs including their surrounding code took 2.8, 42.4, 57.9 and 79.7 ms per clip on average. The middle two stages used 75.5 ms of process CPU time combined. About 2.5 ms per clip fell outside Core ML prediction calls across all four stages. Process CPU time can accumulate on multiple threads.
- **Decoder routing.** In a separate M5 Pro experiment each configuration ran six warm four-line batches of the first request. Keeping stage 0 on CPU and stage 3 on CPU/ANE, switching stages 1–2 from `.cpuAndNeuralEngine` to `.cpuAndGPU` raised mean serial time from 1.849 to 1.958 s and pipeline time from 1.562 to 1.766 s. All six matched blocks slowed down in each mode. In the pipeline, MLX went from 358 to 409 ms per clip, while decoding stayed near 132–133 ms. This supports keeping the GPU available for MLX on this machine.
- **Power and scheduling.** In the six-line M5 Pro run the GPU was active for a larger fraction of the MLX interval at a lower reported clock. Chip power stayed close to 38 W. On the M4, chip power rose from 16.4 to 17.9 W while the GPU clock held steady and energy per audio second fell by about 1%. The measurements do not establish a universal shared power cap. CPU scheduling, memory traffic, thermal limits and background workloads are all plausible. No process was isolated as a cause.
- **Memory.** The MLX-to-codec boundary carries 32 floats per 25 Hz frame, only 12.8 kB for four seconds. Both stages also access much larger weights and activations. This experiment has no hardware cache-miss counter or [DRAM bandwidth measurement](https://developer.apple.com/documentation/xcode/measuring-the-gpus-use-of-memory-bandwidth). Cache interference remains an open question.

## What changed in the sampler?

With the earlier FP16 implementation, FP32 flow state promoted the DiT projections to FP32 repeatedly. The revised sampler casts the DiT inputs and projected context to the checkpoint dtype, keeps normalization statistics, guidance and flow accumulation in FP32, and allows one pending MLX step. It batches timestep modulation and reuses the attention mask and rotary table across blocks. Each adapter selection gets the corresponding projections.

| Chip | Earlier six-line serial → pipeline s | Revised six-line serial → pipeline s |
|---|---:|---:|
| M4 | 16.499 → 15.612 | 10.209 → 9.258 |
| M5 Pro | 10.666 → 10.020 | 3.141 → 2.722 |

These before/after runs used different sessions and include a change to build instrumentation. The large absolute difference cannot be attributed solely to overlap or to the ANE. [Earlier revision](https://github.com/Wybxc/IrodoriKit/commit/36eecdadf6aa086ae2cedfc1f683fb9d1c3c7248) · [Revised runtime](https://github.com/Wybxc/IrodoriKit/commit/aaf2da5be13c4240d2b313a4c267178d449b11c8) · [Size sweep](https://github.com/Wybxc/IrodoriKit/commit/141655211bd8523baa18f8fda85c9b4af2e8dab1)

## Method and limitations

- Apple M4, 10 CPU cores, 10 GPU cores, 16 GB, macOS 26.7.3, Xcode 27.2. Apple M5 Pro, 18 CPU cores, 20 GPU cores, 24 GB, macOS 27.3, Xcode 27.3. Low Power Mode was off. Neither machine was a controlled laboratory environment.
- Xcode Release, MLX Swift 0.33.0, `MLX_ENABLE_TF32=0`, [pinned assets from the experiment](https://github.com/Wybxc/IrodoriKit/tree/adf2cf87779d7033af78a1b5bd9960a47fad4291), fixed seeds, no reference recordings and no adapter changes except in the voice-switching run. Exact software, power mode, other applications, cooling and sentence lengths affect the results.
- One warm-up batch per run, then paired schedules with alternating order. Each batch includes CPU preprocessing through the last returned audio buffer. No loading, file writes, playback, MCP transport or user waiting time. First output is the time to the first complete internal waveform. The Swift callback can deliver it immediately. Synchronous CLI and MCP calls return their file lists after the whole batch completes. Recording jobs expose ready clips incrementally.
- [macmon 0.12.3](https://github.com/vladkens/macmon/releases/tag/v0.12.3) sampled every 100 ms. Energy per audio second integrates estimated chip power by elapsed time and divides by total output duration. No idle baseline was subtracted. Brief operations can be shorter than a sampling window.
- In the CSVs, `main` is FP16 with the standard codec on six lines. `fast` and `fp32` each change one setting from this workload. `twins` and `sizes` are repeated four-second lines. The `old-` prefix denotes the earlier runtime. The stage means cover the revised sampler only. Empty fields indicate unavailable metrics. Per-pair durations are rounded to the available precision.
- These small paired samples describe these runs. They do not establish a universal batch threshold or a device-independent performance ranking.

The [source snapshot for the placement experiment](https://github.com/Wybxc/IrodoriKit/tree/adf2cf87779d7033af78a1b5bd9960a47fad4291) retains the device inspection utility and original asset list. See the [current benchmark guide](../../Benchmarks/README.md) for paired timing and optional power measurement.
