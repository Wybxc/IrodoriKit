# Reproduce a pipeline measurement

For help choosing a configuration, see the [performance guide](../Docs/Performance/README.md).

See the [paired M4 and M5 Pro results](../Docs/Performance/Pipeline.md) and the [published measurements](Results). The benchmark runs both schedules for every workload. The [production scheduler](../Docs/Internals/Scheduling.md) chooses one.

For a [decoder sweep](../Docs/Performance/Decoder.md#reproduce-and-interpret), vary `--gpu-decode` on the same optimized graphs and inspect `gpuDecodeFraction` in each trial.

## Run a paired experiment

Start at the repository root with [local assets](../Docs/Models/Setup.md). The benchmark uses the same model root as the CLI, with FP16 and the standard decoder by default. For a checkout with existing `models/`, set `export IRODORI_HOME="$PWD"` or pass `--models "$PWD/models"`. The logs below stay under the checkout. Python 3.10 or later with the standard library is sufficient for analysis.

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

Use `--model-id fp32` or `--decoder fast` with the matching local assets. To measure FP32 storage with FP16 runtime weights, pass `--model-id fp32 --dtype fp16`. Record both choices. For order effects, pass `--input Benchmarks/workloads/short-long.json` and repeat with `long-short.json`. Keep each workload and decoder in its own log.

To isolate tensor batching, compare the pipeline rows from `--micro-batch 1` and `--micro-batch 2` with the same workload. The serial rows always use one line. Shared rows have the same MLX stage timestamps. The analyzer counts those intervals once for total time and overlap. Check first complete clip latency alongside total time.

## Compare with upstream PyTorch on MPS

For the [M5 Pro comparison](../Docs/Performance/Comparison.md#upstream-pytorch-on-apple-silicon), build `BENCH` above. Set `MODEL` to an absolute path to a [v5 Small RF or MF checkpoint](../Docs/Models/Compatibility.md#generators), `CODEC` to the standard Core ML decoder directory and `STEPS` to 40 for RF or 4 for MF. Start in the IrodoriKit checkout.

```sh
export MODEL STEPS
export LINES="$PWD/Benchmarks/workloads/lines.json"
python3 -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))[:1]))' "$LINES" > artifacts/one.json
for dtype in fp32 fp16; do
  for input in artifacts/one.json "$LINES"; do
    "$BENCH" --model "bench=$MODEL" --dtype "$dtype" --codec "$CODEC" \
      --decoder standard --pairs 3 --input "$input" \
      > "artifacts/$STEPS-$dtype-$(basename "$input").jsonl"
  done
done
```

Discard pair −1. Take the median of the serial times for one line and the pipeline times for six. For the Python side, switch to the [upstream checkout](https://github.com/Aratako/Irodori-TTS/tree/7f0f5ff6230574677b7cdfe6152fce781a02e3f4) with its inference dependencies and [DACVAE weights](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim/tree/2ad9673b0a5e8c81a387e50fe5a83b5d9af97444) available. Use the same exported environment variables and Python 3.12 with torch and torchaudio 2.10.0. Run each runtime separately.

```python
import json, os, time, torch
from infer import InferenceRuntime, RuntimeKey, SamplingRequest

lines = json.loads(open(os.environ["LINES"]).read())
runtime = InferenceRuntime.from_key(RuntimeKey(
    checkpoint=os.environ["MODEL"], model_device="mps", codec_device="mps",
    model_precision="fp32", codec_precision="fp32",
))
for trial in range(-1, 3):
    for n in (1, 6):
        requests = [SamplingRequest(
            **line, num_steps=int(os.environ["STEPS"]), trim_tail=False,
            decode_mode="batch" if n == 6 else "sequential",
        ) for line in lines[:n]]
        torch.mps.synchronize()
        start = time.perf_counter()
        results = runtime.synthesize_batch(requests)
        audio = [result.audio.cpu() for result in results]
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        assert len(audio) == n
        for line, result, x in zip(lines, results, audio):
            assert result.sample_rate == 48000 and x.numel() == 48000 * line["seconds"]
            assert torch.isfinite(x).all() and x.abs().max() > 0.001
        if trial >= 0:
            print(n, trial, elapsed)
```

### v4.1 Small comparison

For the [v4.1 results](../Docs/Performance/V4.md#comparison-with-pytorch-mps), repeat the commands above with each [v4.1 checkpoint](../Docs/Models/Compatibility.md#v41-small). Use separate output folders for MF and PDD4 since both take four steps. Use [upstream v4](https://github.com/Aratako/Irodori-TTS/tree/f01c08cd40c0afa62a862439a5de12f6dcf62054), import the three classes from `irodori_tts.inference_runtime` and pass `no_ref=True` to `SamplingRequest`. The measured environment set `PYTORCH_ENABLE_MPS_FALLBACK=1`.

For PDD, apply the model and sampler replacements from the matching [DeNA four-step](https://huggingface.co/dena-ai/Irodori-TTS-v4.1-Small-PDD-4step/tree/9bde6eee37bb859446b5d8c6e1b1865b56b9df56) or [two-step](https://huggingface.co/dena-ai/Irodori-TTS-v4.1-Small-PDD-2step/tree/6262e32e3ac7f4218c4b95cbaa1029eaf086afa1) model card before constructing the runtime. Use the local checkpoint and MPS devices as above. The example sampler handles a single request. For mixed lengths accept optional `initial_noise` and `latent_mask` keyword arguments, both defaulting to `None`. Start from the supplied noise when present, otherwise keep the original seeded draw. Pass `latent_mask` to each `forward_with_encoded_conditions` call. The runtime supplies both tensors for the six-line batch.

For stage timings, take the PyTorch sample interval once per batch from the first result's `stage_timings` and sum each result's `decode_latent`. In IrodoriKit sum distinct intervals from `encode.start` to `sample.end` and sum the individual decode intervals. A grouped forward appears in every participating row. Counting it once avoids overstating generator time. Decoder and generator work can overlap.

## Measure a voice change

For a workload like the [three-line recording](../Docs/Performance/Pipeline.md#three-line-dialogue-with-a-voice-change), supply a JSON array of three `SpeechRequest` values. Use the same voice description on each, set `adapter` to `low` on the middle request only, and omit `seconds` to enable duration prediction. Pass `--input path.json --adapter "low=$ROLE" --pairs 8` with `ROLE` pointing to your own compatible PEFT directory. The published measurements used a local single-layer adapter. Other adapters will differ in switching cost and output duration.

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

## Check decoder changes

Run from the repository root on Apple Silicon. Supply the extracted optimized decoder and the original five-graph directory. Omit the second directory and count for the shorter package check without an upstream comparison.

```sh
swiftc -O -package-name IrodoriKit Sources/IrodoriKit/{Error,Codec/{CodecSpec,CodecAssets,CoreML,StandardDecoder}}.swift Tests/EndToEnd/DecoderProbe.swift -o /tmp/irodori-probe
/tmp/irodori-probe "$OPT" "$UPSTREAM" 4 > decoder.csv
```

See [timings and numerical limits](../Docs/Performance/Decoder.md#decoder-regression-check). For full inference, `analyze.py` groups trials by precision, decoder, family, generator, steps, line count, GPU target and ANE window width. Run IDs separate repeated pair numbers. Keep distinct checkpoints, workloads, machines and micro-batch settings in separate logs. `gpu_assigned` weights each line by frames. Path milliseconds sum elapsed worker times and can overlap.
