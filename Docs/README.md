# IrodoriKit documentation

| What would you like to do? | Start here | Go further |
|---|---|---|
| Make a WAV in Terminal | [First utterance](CLI/GettingStarted.md) | [Voices and pronunciation](CLI/Synthesis.md) · [Record a dialogue](CLI/Recording.md) · [Command reference](CLI/Reference.md) |
| Give an agent a recording session | [Connect an MCP client](MCP/GettingStarted.md) | [Choose or register a model](MCP/Models.md) · [Direct speech and vocal sounds](MCP/Delivery.md) · [Agent workflows](MCP/Workflows.md) · [Share an engine](MCP/SharedService.md) · [Tool reference](MCP/Reference.md) |
| Add speech to a Mac app | [First Swift integration](Swift/GettingStarted.md) | [Inference](Swift/Inference.md) · [Recording jobs](Swift/RecordingJobs.md) · [Deployment](Swift/Deployment.md) |
| Use my own files | [Prepare or reuse assets](Models/Setup.md) | [Compatibility matrix](Models/Compatibility.md) · [Custom checkpoints and LoRA](Models/CustomModels.md) |
| Evaluate the runtime | [Latency and throughput](Performance/README.md) | [Pipeline](Performance/Pipeline.md) · [Other implementations](Performance/Comparison.md) · [Session costs](Performance/Sessions.md) |
| Change the implementation | [Contribute](../CONTRIBUTING.md) | [Architecture](Internals/Architecture.md) · [Inference](Internals/Inference.md) · [Scheduling](Internals/Scheduling.md) · [Job storage](Internals/JobPersistence.md) |

## Shared reference

- [Speech requests](Reference/SpeechRequests.md) maps text, reading, tags, duration and seeds across interfaces.
- [Voices](Reference/Voices.md) explains how descriptions, recordings, adapters and speaker defaults interact.
- [Recording jobs](Reference/RecordingJobs.md) defines take identities, retries, cursors, recovery and output files.

[Upgrade an installation](CLI/Installation.md#upgrade-the-commands) · [Install the command archive](CLI/Installation.md#release-archive) · [Run a benchmark](../Benchmarks/README.md) · [Changelog](../CHANGELOG.md)
