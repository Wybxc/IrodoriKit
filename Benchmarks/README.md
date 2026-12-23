# Measuring the pipeline

See the [paired M4 and M5 Pro results](../Docs/Performance.md) and the [published measurements](Results). The benchmark runs both schedules for every workload. The [production scheduler](../Docs/Architecture.md#scheduling) chooses one.

## Run a paired experiment

Start at the repository root with [local assets](../Docs/Models.md). These commands use the standard decoder and FP16 by default. Python 3.10 or later with the standard library is sufficient for analysis.

```sh
xcodebuild build -scheme irodori-bench -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig Config/MLX.xcconfig CODE_SIGNING_ALLOWED=NO

BENCH=.build/xcode/Build/Products/Release/irodori-bench
mkdir -p artifacts
"$BENCH" --pairs 6 > artifacts/six.jsonl
python3 Benchmarks/analyze.py artifacts/six.jsonl --csv artifacts/six.csv

"$BENCH" --sizes 1,2,4,8,16 --pairs 6 > artifacts/sizes.jsonl
python3 Benchmarks/analyze.py artifacts/sizes.jsonl
```

Use `--precision fp32` or `--decoder fast` with the matching local assets. For order effects, pass `--input Benchmarks/workloads/short-long.json` and repeat with `long-short.json`. Keep each workload and decoder in its own log.

## Measure a voice change

To reproduce the [three-line recording](../Docs/Performance.md#three-line-dialogue-with-a-voice-change), extract the [example adapter](../Examples/Audio/README.md) and set `ROLE` to its directory. Use `jq` to combine the lines and speaker profiles into a list of speech requests for the benchmark. These two profiles only specify voice and adapter fields.

```sh
ROLE=/absolute/path/to/IrodoriKit-Caption-LoRA-v1
jq -s --slurpfile voices Examples/Audio/speakers.json \
  'map(. + $voices[0][.speaker] | del(.speaker, .line_id))' Examples/Audio/dialogue.jsonl \
  > artifacts/dialogue.json
"$BENCH" --input artifacts/dialogue.json --adapter "low=$ROLE" \
  --precision fp16 --decoder standard --pairs 8 > artifacts/dialogue-fp16-standard.jsonl
python3 Benchmarks/analyze.py artifacts/dialogue-fp16-standard.jsonl
```

Repeat with `--decoder fast`, then with `--precision fp32` for both decoders. Use a distinct filename for each run. For energy estimates, record a separate macmon log per configuration as described below.

## Optional power measurements

In a second terminal at the repository root, start [macmon](https://github.com/vladkens/macmon) before running the benchmark. Allow a few seconds of readings at each end.

```sh
macmon pipe -i 100 > artifacts/twins.power
```

In the original terminal, run the pair experiment, wait for the last power samples, then stop macmon with Control-C. Run the analyzer once the monitor has stopped.

```sh
"$BENCH" --input Benchmarks/workloads/twins.json --pairs 12 > artifacts/twins.jsonl
python3 Benchmarks/analyze.py artifacts/twins.jsonl --power artifacts/twins.power --csv artifacts/twins.csv
```

## Reading the results

Both schedules run the same runtime. The benchmark uses the six fixed-duration requests in [lines.json](workloads/lines.json), with 26 seconds of requested audio. Pass `--input path.json` for other workloads, including dynamic duration, voice references and adapter switches. A warm-up batch is labeled pair -1 and omitted from the summary. The first request in a process can be much slower due to Core ML graph specialization and Metal shader compilation.

Each measured pair runs both schedules back to back. The order flips each pair. Output is discarded after collecting timings, so there is no WAV serialization or disk I/O inside a trial. The JSONL records stage boundaries in monotonic seconds. Elapsed time covers the first preparation through the last returned buffer. Batch RTF is elapsed time divided by the total duration of the returned waveforms.

The pipeline overlaps the CPU frontend for i+1 and the Core ML decoder for i-1 with the current MLX pass. `overlap_ms` sums intersections of each decode interval with the following MLX conditioning-through-sampling interval. These are host-observed stage intervals, including dispatch, synchronization and CPU work. They do not establish the duration of simultaneous hardware instructions. The first clip is always a complete waveform.

The optional analyzer aligns macmon samples by wall time, weights each reading by its overlap with the trial and integrates chip power to estimate joules per generated audio second. GPU clock averages cover the MLX stage only. The GPU/ANE coactivity column counts 100 ms sampling windows with GPU activity above 25% and ANE power above 0.05 W. This is coarse telemetry, particularly for the fast decoder. Very short bursts can fall in the same window even during serial scheduling. Other apps, charging, cooling and memory traffic can change the result. Do not interpret differences as proof of a specific power cap.

A run with power collection produces a timing log (`.jsonl`), a machine-wide telemetry log (`.power`) and a summary (`.csv`). Keep raw logs local. Record hardware, OS, power mode, build settings, model revision and background load when comparing runs.


## Scaling with batch size

With `--sizes`, the benchmark repeats the first request from the input for every size. It loads one engine, warms two copies, rotates the order of the sizes each round and alternates schedule order within each size. The analyzer pairs only equal-sized batches. This isolates the effect of queue length from differences in input length, shape and seed. No generated speech is cached.

With identical stage times and no contention, let C, G and D denote preparation, MLX and decoding time per item. A serial batch takes N × (C + G + D). With perfect overlap the pipeline takes C + G + D + (N − 1) × max(C, G, D). For these speech workloads G is usually the longest stage. The first item cannot overlap with a previous decode, so two items capture half the theoretical steady-state fraction of saved time, four capture three quarters and eight capture seven eighths. This is a scheduling model. Use measurements for actual throughput, first-output latency and energy.

## Unequal durations

[short-long.json](workloads/short-long.json) and [long-short.json](workloads/long-short.json) use the same two utterances in opposite orders. Each batch requests eight seconds of audio. In a two-item pipeline the first decode can overlap the second MLX pass. The final decode remains on the critical path. Ignoring frontend work, the potential saving at unchanged stage times is the smaller of the first decode and the second MLX pass. Compare `prior_decode_ms` and `mlx_last_ms` from the serial run with the measured wall-time change. Keep the caller's requested order for actual speech.

## Where the time went

Use [twins.json](workloads/twins.json) to compare two copies of the exact same request, including duration and seed. The first MLX stage always runs before the first decode. Only the second MLX stage can overlap the decoder. Compare the first-to-second change in each schedule to check for order effects. Report the total batch time as well. A fast first stage can hide a slower second one.

The analyzer splits the batch wall time into three non-overlapping components.

- `mlx_total_ms` sums the host intervals from conditioning through the end of sampling.
- `last_decode_ms` is the final decode. There is no later request to hide it behind.
- `other_ms` includes uncovered decoding, frontend work, adapter changes and scheduling gaps. On serial runs it includes every prior decode.

When the sampler takes longer than the previous decoder, serial `prior_decode_ms` is the approximate amount of decode time a perfect overlap could remove if stage durations stayed fixed. The observed `overlap_ms` can be larger if work slows down in the pipeline. Only wall-clock measurements show the elapsed-time saving. Use the measured changes in the three components to explain the actual difference.

Frequency and activity readings are system-wide. `pcpu_mhz` covers the full trial, `gpu_mhz` and `gpu_active_pct` cover MLX intervals. They can reveal drift between trials, but they cannot identify another process or quantify cache evictions. The measurements do not include a DRAM bandwidth counter or per-process power.
