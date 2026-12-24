# How much GPU work should the standard decoder use?

[Locate the optimized 48 kHz decoder](../Models/Setup.md#get-the-standard-decoder) first. The smaller ANE window works automatically. GPU decoding is **off by default**. A positive `--gpu-decode` shares Stage 3 with the GPU that also runs the MLX sampler.

## Choose a starting fraction

These are starting points for **4–5 second lines** with the optimized graphs. The runtime applies your setting across the engine. It does not detect the chip or change the fraction when a server switches models.

| Workload | M4 (10 GPU cores) | M5 Pro (20 GPU cores) |
|---|---:|---:|
| Single line or serial, based on isolated decoding | 0.17 | 0.40 |
| RF pipeline | 0 | 0 |
| v4.1 MF and PDD4 pipelines | 0 | 0.30 |
| v4.1 PDD2 pipeline | 0 | 0.40 |
| Mixed workloads or unknown devices | 0 | 0 |

For example, on M5 Pro with a PDD2 checkpoint, an optimized decoder directory and a local batch file:

```sh
irodori batch --model "studio=$MODEL" --codec "$OPT" --gpu-decode 0.40 --input "$LINES"
```

Use `0.40` for 40%. Valid targets run from 0 through 1. A positive target rounds to whole GPU tiles, with at least one tile on each path. Even 1 retains an ANE prefix. Inputs shorter than 26 latent frames stay on the ANE path. Fast (24 kHz) accepts only zero. The [batch schedule](Pipeline.md) is independent.

Use `irodori doctor` with the same options to check the ANE window and target. Set the fraction on [MCP server launch](../MCP/Models.md) or via [Swift options](../Swift/Inference.md). Preserve the same fraction and decoder files when resuming jobs.

## Independent decoding

[Window sweep](../../Benchmarks/Results/dacvae-windows.csv), median milliseconds for **all four stages**. We rotated the order for nine warm rounds per length using the same synthetic input, 32 channels of `sin(0.1 * index)` per frame. The original graphs use a 1536-wide Stage 3. The first change rewrites Stages 1 and 2 using polyphase convolutions. The second reduces the ANE window to 576. The final column splits Stage 3 between that graph and a separate GPU instance of the original 1536 graph.

| Mac | Audio | Original | Polyphase | + ANE 576 | + best tested split | GPU tiles / actual share |
|---|---:|---:|---:|---:|---:|---:|
| M4 | 4 s | 171.73 | 103.31 | 82.82 | 75.14 | 1 / 12.7% |
| M4 | 5 s | 204.59 | 125.78 | 98.94 | 91.96 | 2 / 20.3% |
| M5 Pro | 4 s | 113.63 | 78.34 | 73.57 | 54.29 | 3 / 38.0% |
| M5 Pro | 5 s | 137.79 | 96.61 | 88.48 | 65.48 | 4 / 40.5% |

The share describes positions in the Stage 3 input. Each GPU tile covers 1516 new positions after overlap, plus 10 at the external edge of the last tile. At 4 and 5 seconds, a target of 0.17 selects one and two tiles respectively. A target of 0.40 selects three and four. The Core ML configurations permit CPU plus ANE and CPU plus GPU respectively. Hardware utilization was not measured.

The small ANE path took 55.77 ms on M4 and 51.63 ms on M5 Pro for Stage 3 alone at 4 seconds. Moving three tiles to GPU increased that stage to 81.87 ms on M4 but reduced it to 32.69 ms on M5 Pro. A fixed ratio for all Macs would miss this difference.

## Six-line pipeline

[Full results and trial counts](../../Benchmarks/Results/dacvae-pipeline.csv). Median wall time in **milliseconds** for [six lines](../../Benchmarks/workloads/lines.json), 26 seconds of audio. The original column uses the upstream decoder. Percentage columns use both graph optimizations. A dash indicates an untested setting.

| Model | Mac | Original | 0% | 10% | 17% | 20% | 30% | 35% | 40% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4.1 MF | M4 | 1375.5 | 776.5 | 884.2 | 969.6 | 1016.1 | — | — | 1220.7 |
| v4.1 MF | M5 Pro | 802.8 | 529.5 | 489.8 | 475.3 | 464.8 | 433.7 | 460.9 | 449.8 |
| v4.1 PDD4 | M4 | 1375.9 | 780.1 | 892.7 | 934.4 | 1020.7 | — | — | 1246.6 |
| v4.1 PDD4 | M5 Pro | 906.2 | 554.4 | 500.7 | 488.9 | 460.5 | 440.4 | 446.5 | 479.8 |
| v4.1 PDD2 | M4 | 1260.1 | 603.9 | 600.2 | 634.6 | 716.8 | 766.7 | — | 920.2 |
| v4.1 PDD2 | M5 Pro | 762.5 | 498.3 | 455.4 | 445.1 | 424.5 | 408.8 | 378.5 | 374.5 |
| v5 RF | M4 | 8630.3 | 8548.3 | 8645.8 | 8658.1 | — | — | — | — |
| v5 RF | M5 Pro | 1714.6 | 1650.2 | 1785.8 | 1734.8 | 1825.8 | 1659.7 | — | 1714.0 |

M4 shows why the schedule matters. In the [first three serial trials](../../Benchmarks/Results/dacvae-m4-pairs.csv) MF and PDD4 each took about 1234 ms at zero and 1146 ms at 17%. In the pipeline, zero won for both, including a second pass that ran 10% before zero. The CSV uses seconds and marks repeats with a trailing `b`.

On M5 Pro, a finer sweep changed the choice for MF and PDD4. At 30% the six-line pipeline finished in 434 and 440 ms respectively. At 40% it took 450 and 480 ms. The GPU also samples the next line. A faster decode can delay that work. Compare total elapsed time for your script before adopting a setting.

On M4, PDD2 at 10% saved about 41 ms of cumulative decoding compared with 0%, while cumulative generation rose by 121 ms. The pipeline saved only 3.7 ms overall. Both settings had nine trials including reversed repeats. At 40%, the batch took 920 ms. On M5 Pro the PDD2 median was 374 ms at 40% and 498 ms at 0%. The 35–50% sweep spanned about 11 ms across four settings with 12 trials each. Treat nearby results as a range.

With v5 RF on M5 Pro, moving from 0% to 40% reduced cumulative decoding from 535 to 400 ms but increased generation from 1464 to 1580 ms. Total time rose. These timings cannot distinguish GPU queueing, memory contention and power limits. Separate stages overlap, so their totals do not add up to wall time.

## Reproduce and interpret

Use the [Release benchmark](../../Benchmarks/README.md) from the repository root. Set `MODEL` to a local checkpoint and `OPT` to the converted folder. Use a different output directory per model. Repeat with the original decoder at zero to establish a baseline.

```sh
for share in 0 0.10 0.17 0.20 0.30 0.35 0.40; do
  "$BENCH" --model "bench=$MODEL" --dtype fp16 --codec "$OPT" \
    --gpu-decode "$share" --pairs 3 > "trial-$share.jsonl"
done
```

- One plugged-in M4 on macOS 26.7.3 and one plugged-in M5 Pro on macOS 27.3. The window sweep, M4 pipeline and M5 Pro RF/PDD2 used an experimental build based on `48459fd`. The M5 Pro MF/PDD4 reruns used the integrated Release benchmark at `b75f1ca`. Compare settings within a row. OS, background load and build differences limit cross-device conclusions.
- FP16 inference, standard 48 kHz output, v5 Small RF (40 steps) and [v4.1 Small MF, PDD4 and PDD2](../Models/Compatibility.md#v41-small). No adapters or reference recordings. Warm each process once, alternate serial and pipeline for three pairs and keep pipeline rows with `pair >= 0`. Pool repeats before taking medians. Exclude loading and WAV writes.
- In the pipeline CSV, `orig` means upstream graphs, `base` means polyphase only, and numeric settings give the requested GPU percentage with both optimizations. Generation counts each distinct encode-to-sample interval once. Decode sums clip intervals. First measures time through the first completed decode. Each column has its own median.
- FP16 operations and device placement can change samples. On M5 Pro, 12 synthetic input lengths from 13 to 769 frames produced finite values and exactly 1920 samples per frame. At 100 and 125 frames, the 40% waveform had a signal-to-error ratio of about 30 dB relative to the optimized single-device result. This does not establish perceptual equivalence. The tests do not quantify whole-pipeline energy use.

## Decoder regression check

[Four paired timings per length](../../Benchmarks/Results/dacvae-regression-m5-pro.csv) on M5 Pro, macOS 27.3, DACVAE v1.0.0. The [probe](../../Tests/EndToEnd/DecoderProbe.swift) uses a deterministic sinusoidal latent, warms all paths and rotates execution order. Median decoder time in milliseconds follows. These measurements exclude MLX sampling and loading.

| Frames | Upstream | Polyphase 1536 | Polyphase 576 | 576 with 40% GPU target |
|---:|---:|---:|---:|---:|
| 25 | 33.25 | 22.02 | 21.71 | 21.74 |
| 26 | 40.83 | 29.59 | 22.58 | 23.19 |
| 100 | 111.59 | 77.41 | 72.24 | 57.27 |
| 125 | 134.34 | 95.01 | 86.38 | 65.50 |
| 769 | 799.60 | 584.72 | 531.02 | 378.87 |

For each length we compare PCM once before timing. The minimum signal-to-error ratios between adjacent columns were 42.20, 60.16 and 28.67 dB respectively (regression limits 32, 45 and 20 dB). Below 26 frames the split path stayed on one device and matched exactly (`inf`). Across split cases, peak absolute error within 128 samples either side of the join was 0.00654 or less. The change in the sample step across the join was below 0.00313 (limits 0.025 and 0.015). These checks detect numerical regressions. Audibility requires listening tests.

In Swift, read `metrics.stage3` for each standard decode. A target of 1% assigned 11.74% of frames in a six-line PDD2 run because each eligible line needs at least one GPU window. The assigned share describes valid output coverage. Path times can overlap and Core ML can choose device placement. Neither metric measures hardware utilization.
