# IrodoriKit

Local Japanese speech synthesis for Apple Silicon. This standalone Swift project targets [Irodori TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small), its [FP16 conversion](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16), and compatible PEFT LoRA adapters.

## First milestone

- Load local 40-step rectified flow checkpoints and reuse the model across requests.
- Switch between the base and named LoRAs without accumulating deltas.
- Share one request format across Swift, a batch CLI, and a local stdio MCP server.
- Keep weights, reference recordings and generated audio outside version control.

The numerical implementation builds on [mlx-audio-swift at 696723e](https://github.com/Wybxc/mlx-audio-swift/tree/696723e70cf37f7f18c7cec796c6b05f6ccd03c9). See [LICENSE](LICENSE) for the MIT terms. Check each model and adapter license separately. Use voices only with permission.
