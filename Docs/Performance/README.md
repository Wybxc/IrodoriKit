# How fast is IrodoriKit?

For the standard 48 kHz decoder, [choose a GPU fraction by chip and workload](Decoder.md). Start with the smaller ANE window. GPU sharing is opt-in.

For v4.1 Small, [compare all four generators with PyTorch MPS](V4.md#comparison-with-pytorch-mps). On the six-line script, IrodoriKit took 2.479 s for RF and 0.751–0.844 s for the distilled models with FP16 generator weights. See also [first clip and numerical checks](V4.md).

For v5 PDD4, PDD2 and MeanFlow, see [timing and LoRA transfer on M5 Pro](Distilled.md).

For interactive speech, look at time to one **complete clip**. For a script, look at time to the **last clip**. The following measurements describe specific historical builds of the original v5 Small 40-step sampler. Performance on current `main`, another Mac or a different script can vary.

For newer builds, [sampling adjacent RF lines together](Pipeline.md#sampling-two-rf-lines-together) reduced median pipeline time from 2.584 to 1.702 seconds on the six-line M5 Pro test. The first clip arrived about 111 ms later. See the [decoder window measurements](Pipeline.md#standard-decoder-windows) for the lengths that benefit from narrower tiles.

## How long does one line take?

A four-second line took **508 ms on M5 Pro** and **1.658 s on M4** on average with an already loaded engine. The [single-line trials](Pipeline.md#scaling-with-queue-depth) used revision `1416552`, FP16, the standard 48 kHz decoder and six serial runs per chip. Timing starts at text preparation and ends with a complete waveform in memory. No file writing or streaming playback is included.

## How quickly can I render a script?

On **M5 Pro · v0.2.0 Release · FP16 · standard 48 kHz**, [six fixed lines](../../Benchmarks/workloads/lines.json) produced 26 seconds of speech. The means below cover six alternating pairs after warm-up, without model loading, WAV writing, reference audio or an adapter.

| Time or rate | Serial | Pipeline |
|---|---:|---:|
| First complete waveform | 456 ms | 476 ms |
| Entire batch | 2.839 s | **2.286 s** |
| Real-time factor (elapsed / audio) | 0.109 | 0.088 |
| Audio seconds per second of inference | 9.2 | **11.4** |

The batch finished **19.5% sooner** by the ratio of mean times. The median of the six paired reductions was 18.05%. The first waveform arrived 20 ms later on average. If two lines are already available, send them together. Waiting for more lines adds time outside this benchmark.

[Release trials and power](Pipeline.md#release-build-check) · [Raw measurements](../../Benchmarks/Results/release-m5-pro.csv) · [Unequal line lengths](Pipeline.md#two-lines-with-different-lengths)

## What does a cold start cost?

For a 1.5-second clip on **M5 Pro · FP16 · 48 kHz**, seven calls per setup gave these medians. This [session experiment](Sessions.md#latency-to-a-complete-clip) used the version recorded in [ee958cb](https://github.com/Wybxc/IrodoriKit/commit/ee958cb71e074502103223c822158ac06c67709c). It includes the WAV write and tool response. New processes also include launch and the MCP handshake. OS caches were allowed to stay warm.

| Client | Median to saved WAV |
|---|---:|
| Fresh private server each time | 877 ms |
| Same warm stdio session | **421 ms** |
| Fresh proxy to a warm shared service | 525 ms |

Reuse one connection when possible. A [shared service](../MCP/SharedService.md) helps clients that restart frequently. Its first proxy call with an unloaded engine took 921 ms in this run. A fast job receipt measures acceptance. [Time to a ready file](Sessions.md#delivery-and-response-size) measures delivery.

## How does it compare with upstream PyTorch?

On one M5 Pro, the original 40-step model rendered six lines (26 seconds of 48 kHz audio) in a median **7.994 s with PyTorch MPS**, **5.502 s with IrodoriKit FP32** and **2.400 s with IrodoriKit FP16**. The generators used the same checkpoint. IrodoriKit used the standard Core ML decoder in both cases. See the [single-line and batch results for RF and MeanFlow](Comparison.md#upstream-pytorch-on-apple-silicon) for precision and timing details.

## How does it compare with the earlier MLX port?

In a separate [M5 Pro comparison](Comparison.md#m5-pro-comparison-on-the-original-model), the MLX port at `696723e` averaged **13.380 s** for the same 26 seconds of FP16 speech. IrodoriKit at `aaf2da5` averaged **3.141 s** serial and **2.722 s** pipelined. Both used 40 steps, 48 kHz output and warm inference without file writes.

The sampler's precision handling, reused calculations, decoder and scheduling all changed. Build instrumentation and system load also differed. Use the paired results above to estimate the effect of scheduling alone. Four-step MF and two-step PDD2 use different generators. [Waveform comparisons](Comparison.md#output-comparison) measure numerical agreement and cannot establish listener preference.

## Which precision, decoder and schedule should I choose?

| Decision | Starting point | Evidence and tradeoff |
|---|---|---|
| FP16 or FP32 | Start with FP16. Keep FP32 when matching an FP32 reference matters. | On the M5 Pro `aaf2da5` comparison, warm pipelined inference took 2.722 s in FP16 and 7.984 s in FP32. Compare [storage and runtime types](../Models/Compatibility.md) separately. |
| 48 or 24 kHz | Use standard for 48 kHz output. Try Fast Decoder when 24 kHz fits the project. | In the [v0.2.0 M5 Pro dialogue](Pipeline.md#three-line-dialogue-with-a-voice-change), FP16 serial decoding of the first two lines took a median 499 ms at 48 kHz and 12 ms at 24 kHz. These are decoder times alone. |
| Serial or pipeline | Keep `auto` for normal use. It pipelines two or more standard lines and runs single lines and Fast Decoder serially. | The same three-line test saved a median 15.86% per pair at 48 kHz and 1.53% at 24 kHz in FP16. Fast Decoder left little work to overlap. Both modes can be forced for comparison. |

[Reproduce a measurement](../../Benchmarks/README.md) · [How scheduling works](../Internals/Scheduling.md) · [Documentation](../README.md)
