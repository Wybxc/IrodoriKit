# PDD4, PDD2 and MeanFlow on M5 Pro

For existing character LoRAs, try **PDD4** first. With the standard decoder it finished four lines within 27 ms of PDD2 in this run and retained more of the RF voice similarity on average. **PDD2** saved more time with the fast decoder. **MeanFlow** also takes four steps and accepts references and style. Leave out voice descriptions with MeanFlow.

## Warm inference

Elapsed seconds for one, two or four copies of the [first benchmark line](../../Benchmarks/workloads/lines.json), four seconds of speech per copy. Each cell is the median of four warm runs using the schedule chosen by auto. Single lines and the 24 kHz fast decoder use serial execution. Multiple lines with the 48 kHz standard decoder use the pipeline.

| Generator | Decoder | One line | Two lines | Four lines |
|---|---|---:|---:|---:|
| RF | standard | 0.607 | 1.284 | 2.395 |
| PDD4 | standard | 0.208 | 0.365 | 0.668 |
| PDD2 | standard | 0.188 | 0.339 | 0.641 |
| MF | standard | 0.203 | 0.362 | 0.669 |
| RF | fast | 0.345 | 1.048 | 1.473 |
| PDD4 | fast | 0.074 | 0.109 | 0.224 |
| PDD2 | fast | 0.033 | 0.064 | 0.122 |
| MF | fast | 0.065 | 0.157 | 0.268 |

On the standard decoder, median per-line sampling time in the four-line serial runs fell from 46 ms with PDD4 to 25 ms with PDD2. Decoding alone took about 150 ms for each. Once decode dominates the pipeline, saving a sampling step has less effect on total time.

[Paired times](../../Benchmarks/Results/distilled-m5-pro.csv) come from [0b87f69](https://github.com/Wybxc/IrodoriKit/commit/0b87f69), Release, Apple M5 Pro, upstream FP32 checkpoints loaded in FP16. The harness alternated serial and pipeline order within each model. Models ran separately, so load and thermals can affect comparisons. Fast decoder timings varied appreciably. These trials exclude model loading, WAV writes, adapters and references. Use the [benchmark build instructions](../../Benchmarks/README.md) and repeat for each [checkpoint](../Models/Compatibility.md#generators) and decoder.

```sh
"$BENCH" --model "bench=$MODEL" --dtype fp16 --decoder standard --codec "$CODEC" \
  --pairs 4 --sizes 1,2,4 > artifacts/paired.jsonl
```

## Voice transfer

Six existing RF PEFT adapters included a saved duration predictor and left the final output projection unchanged. For each of four Japanese sentences, the MCP client rendered the base, all six roles in sequence, then the base again with the same seed. Each batch produced seven distinct non-silent waveforms and recovered the original base PCM byte for byte. All six adapters passed this check on PDD4, PDD2 and MF in both FP16 and FP32. Check [target shapes](../Models/Compatibility.md#adapters) separately for other adapters.

We compared each role clip to six RF FP16 centroids built from the other three sentences per role. Each speaker encoder used 16 kHz resampled audio and normalized embeddings. The table shows mean cosine similarity to the intended role, mean similarity to the other five, and how often the intended role ranked first out of six. Each row has 24 queries. RF itself sets a baseline for how well each encoder separates these voices across sentences.

| Generator | CAM++ same / other | First | WeSpeaker same / other | First |
|---|---:|---:|---:|---:|
| RF FP16 | .682 / .540 | 18 | .621 / .438 | 15 |
| PDD4 FP16 | .707 / .549 | 18 | .664 / .451 | 18 |
| PDD2 FP16 | .650 / .517 | 15 | .601 / .437 | 16 |
| MF FP16 | .671 / .537 | 16 | .599 / .427 | 16 |
| PDD4 FP32 | .701 / .548 | 18 | .656 / .451 | 19 |
| PDD2 FP32 | .643 / .515 | 15 | .593 / .435 | 16 |
| MF FP32 | .670 / .536 | 15 | .599 / .425 | 16 |

For one role, WeSpeaker similarity dropped from .790 on RF to .498 on PDD2 FP16. Another role never ranked first on PDD4 FP16 with either encoder. Check individual voices before switching a recording. The small sample, automatic durations and non-Japanese speaker encoders (3D-Speaker CAM++ zh/en and WeSpeaker VoxCeleb ResNet34 en) limit interpretation. These scores cannot establish intelligibility, naturalness or listener preference. The private adapters and recordings are excluded.

## Sampler check

A separate FP32 check reused the Swift encoder outputs and initial noise for one two-second utterance per generator. We evaluated the [upstream PyTorch DiT](https://github.com/Aratako/Irodori-TTS/blob/7f0f5ff6230574677b7cdfe6152fce781a02e3f4/irodori_tts/model.py) with the matching PDD head and cosine schedule or MeanFlow interval and uniform schedule. Final latent relative L2 errors against PyTorch were 2.41e-5 for PDD4, 7.67e-6 for PDD2 and 5.91e-6 for MF. This isolates the sampler. It leaves tokenization, conditioning encoders and waveform decoding outside the numerical comparison.
