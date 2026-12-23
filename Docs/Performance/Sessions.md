# MCP session measurements

[Performance overview](README.md) · [Experiment sources at adf2cf8](https://github.com/Wybxc/IrodoriKit/tree/adf2cf87779d7033af78a1b5bd9960a47fad4291)

For one client that stays connected, reuse its stdio session. For frequent client restarts or work that needs to continue between clients, connect to a shared service. Both arrangements reuse the same engine implementation. See [shared service setup](../MCP/SharedService.md) and [protocol lifecycle](../MCP/Reference.md#lifecycle).

## Latency to a complete clip

On an M5 Pro with v5 Small FP16 and the standard 48 kHz decoder, we synthesized the same fixed 1.5-second utterance with seed 42. Each row has seven requests. Timings include WAV writing and receiving the result. For new clients, timing starts before process launch and includes the handshake. The same-session row times just the tool call after warm-up. All output WAVs were byte-identical.

| Client and engine | Median | Range |
|---|---:|---:|
| New private stdio process each time | 877 ms | 784–1,481 ms |
| Reuse one warm stdio session | 421 ms | 370–483 ms |
| New stdio proxy each time, warm shared service | 525 ms | 384–662 ms |

The first proxy call with an unloaded service took 921 ms. After loading the model, new proxies took 40% less time at the median than new private processes in this run. The difference between the two warm rows includes process setup, protocol handling and runtime variation. It cannot be attributed to socket overhead alone. This was one local run in a fixed order. OS caches, thermal state and background load can change timings.

## Idle release

With a two-second idle timeout for the test, the shared backend's resident set reported by `ps` was 11.7 MiB at startup, 2,512.5 MiB after synthesis and 120.4 MiB after releasing the idle engine. The next request reloaded it and completed in 653 ms. RSS is a process memory measurement. It does not capture total system memory, accelerator allocation or energy use. The default timeout is 0 to keep a loaded session warm. A positive timeout such as `--idle-seconds 300` is useful for intermittently used shared services.

## Delivery and response size

On the warm service, the 32-item job returned its receipt in 4.9 ms. The first ready event arrived 0.640 seconds after submission, and the entire job completed in 14.632 seconds. These are separate milestones in one run. Small initial response time does not measure synthesis speed.

| 32 identical input lines with distinct IDs | Tool result, bytes | Structured content alone, bytes |
|---|---:|---:|
| Synchronous `irodori_batch` | 38,972 | 18,491 |
| `irodori_submit` receipt | 906 | 403 |
| One `irodori_status` page after completion | 8,918 | 3,991 |

The receipt plus one completed page used 74.8% fewer bytes than the synchronous result. This compares compactly re-encoded tool results including their compatibility text blocks, excluding JSON-RPC envelopes, request bodies and any intermediate polls. Reading many small pages adds per-page overhead. A local consumer can follow `results.jsonl` without repeated MCP calls. Output path lengths affect sizes. Full per-item metrics remain on disk.

## Historical measurements

The [raw measurements](../../Benchmarks/Results/session-timings.json) include the individual latencies. The [source snapshot for this experiment](https://github.com/Wybxc/IrodoriKit/tree/adf2cf87779d7033af78a1b5bd9960a47fad4291) includes the session benchmark and its client. Use that revision with the FP16 model and standard decoder to reproduce the seven-round experiment. Message sizes describe the protocol at that revision.
