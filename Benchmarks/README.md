# Measuring the pipeline

See [paired M4 and M5 Pro results](../Docs/Performance.md) for end-to-end timings, first waveform latency, energy and decoder placement.

The production default is [automatic scheduling](../README.md#automatic-scheduling). This developer harness explicitly runs both modes for every size and decoder so the measurements stay comparable.

Use `Scripts/build.sh irodori-bench`, then run from the repository root with the models prepared. Install [macmon](https://github.com/vladkens/macmon) separately for power measurements.

```sh
Scripts/measure.sh artifacts/standard --precision fp16 --decoder standard --pairs 6
Scripts/measure.sh artifacts/sizes --precision fp16 --decoder standard --sizes 1,2,4,8,16 --pairs 6
Scripts/measure.sh artifacts/twins --precision fp16 --decoder standard --input Benchmarks/twins.json --pairs 12
Scripts/measure.sh artifacts/short-long --precision fp16 --decoder standard --input Benchmarks/short-long.json --pairs 10
Scripts/measure.sh artifacts/long-short --precision fp16 --decoder standard --input Benchmarks/long-short.json --pairs 10
Scripts/measure.sh artifacts/fast --precision fp16 --decoder fast --pairs 4
Scripts/measure.sh artifacts/original --precision fp32 --decoder standard --pairs 4
```

Both schedules run the same runtime. The benchmark uses the six fixed-duration requests in [lines.json](lines.json), with 26 seconds of requested audio. Pass `--input path.json` for other workloads, including dynamic duration, voice references and adapter switches. A warm-up batch is labeled pair -1 and omitted from the summary. The first request in a process can be much slower due to Core ML graph specialization and Metal shader compilation.

Each measured pair runs both schedules back to back. The order flips each pair. Output is discarded after collecting timings, so there is no WAV serialization or disk I/O inside a trial. The JSONL records stage boundaries in monotonic seconds. Elapsed time covers the first preparation through the last returned buffer. Batch RTF is elapsed time divided by the total duration of the returned waveforms.

The pipeline overlaps the CPU frontend for i+1 and the Core ML decoder for i-1 with the current MLX pass. `overlap_ms` sums intersections of each decode interval with the following MLX conditioning-through-sampling interval. These are host-observed stage intervals, including dispatch, synchronization and CPU work. They do not establish the duration of simultaneous hardware instructions. The first clip is always a complete waveform.

The optional analyzer aligns macmon samples by wall time, weights each reading by its overlap with the trial and integrates chip power to estimate joules per generated audio second. GPU clock averages cover the MLX stage only. The GPU/ANE coactivity column counts 100 ms sampling windows with GPU activity above 25% and ANE power above 0.05 W. This is coarse telemetry, particularly for the fast decoder. Very short bursts can fall in the same window even during serial scheduling. Other apps, charging, cooling and memory traffic can change the result. Do not interpret differences as proof of a specific power cap.

Each prefix produces a timing log (`.jsonl`), a machine-wide telemetry log (`.power`) and a summary (`.csv`). Keep raw logs local. Record hardware, OS, power mode, build settings, model revision and background load when comparing runs.


## Scaling with batch size

With `--sizes`, the benchmark repeats the first request from the input for every size. It loads one engine, warms two copies, rotates the order of the sizes each round and alternates schedule order within each size. The analyzer pairs only equal-sized batches. This isolates the effect of queue length from differences in input length, shape and seed. No generated speech is cached.

With identical stage times and no contention, let C, G and D denote preparation, MLX and decoding time per item. A serial batch takes N × (C + G + D). With perfect overlap the pipeline takes C + G + D + (N − 1) × max(C, G, D). For these speech workloads G is usually the longest stage. The first item cannot overlap with a previous decode, so two items capture half the theoretical steady-state fraction of saved time, four capture three quarters and eight capture seven eighths. This is a scheduling model. Use measurements for actual throughput, first-output latency and energy.

## Unequal durations

[short-long.json](short-long.json) and [long-short.json](long-short.json) use the same two utterances in opposite orders. Each batch requests eight seconds of audio. In a two-item pipeline the first decode can overlap the second MLX pass. The final decode remains on the critical path. Ignoring frontend work, the potential saving at unchanged stage times is the smaller of the first decode and the second MLX pass. Compare `prior_decode_ms` and `mlx_last_ms` from the serial run with the measured wall-time change. Keep the caller's requested order for actual speech.

## Where the time went

Use [twins.json](twins.json) to compare two copies of the exact same request, including duration and seed. The first MLX stage always runs before the first decode. Only the second MLX stage can overlap the decoder. Compare the first-to-second change in each schedule to check for order effects. Report the total batch time as well. A fast first stage can hide a slower second one.

The analyzer splits the batch wall time into three non-overlapping components.

- `mlx_total_ms` sums the host intervals from conditioning through the end of sampling.
- `last_decode_ms` is the final decode. There is no later request to hide it behind.
- `other_ms` includes uncovered decoding, frontend work, adapter changes and scheduling gaps. On serial runs it includes every prior decode.

When the sampler takes longer than the previous decoder, serial `prior_decode_ms` is the approximate amount of decode time a perfect overlap could remove if stage durations stayed fixed. The observed `overlap_ms` can be larger if work slows down in the pipeline. It is not an elapsed-time saving. Use the measured changes in the three components to explain the actual difference.

Frequency and activity readings are system-wide. `pcpu_mhz` covers the full trial, `gpu_mhz` and `gpu_active_pct` cover MLX intervals. They can reveal drift between trials, but they cannot identify another process or quantify cache evictions. The measurements do not include a DRAM bandwidth counter or per-process power.

## Decoder placement

Run `xcrun swift Scripts/placement.swift models` to inspect the graphs selected for the fixed benchmark lengths. The script uses Apple's [MLComputePlan](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode). It reports preferred devices for operations with an assigned device and adds their relative cost estimates within each graph. The estimates do not measure time or power. A graph may have no cost estimates. Repeat the inspection on the target OS and hardware.

The standard decoder's first graph requests the CPU. The other graphs request [CPU and Neural Engine](https://developer.apple.com/documentation/coreml/mlcomputeunits/cpuandneuralengine). Core ML may still schedule expensive operations on the CPU. Only the MLX stage requests the GPU.
