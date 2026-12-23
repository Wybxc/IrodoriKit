# Use a local export or LoRA

Start with a [supported generator](Compatibility.md#generators) and [one decoder](Setup.md). The examples assume the standard decoder is installed. To use a local snapshot instead, add `--codec /path/to/snapshot`. MCP hosts can pass the same model options when launching the server.

The named model examples use the [multi-model preview](../CLI/Installation.md#multi-model-preview). For Homebrew 0.3.1, use the [released examples](https://github.com/Wybxc/IrodoriKit/blob/v0.3.1/Docs/Models/CustomModels.md).

## Select a checkpoint

For an upstream directory containing `model.safetensors`, give the directory a name. One named registration becomes the default. A running MCP server can also [register a local path](../MCP/Models.md#register-a-path) directly.

```sh
irodori doctor --model studio=./Irodori-TTS-v5-Small
irodori speak --model studio=./Irodori-TTS-v5-Small --text 'こんにちは。' --play
```

To obtain the original FP32 checkpoint in the standard layout, allow about 4.8 GB and use the external `hf` CLI.

```sh
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download Aratako/Irodori-TTS-v5-Small \
  --revision 041d283300abd513046421c706165700e0b2c1dd \
  model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp32"
irodori speak --model-id fp32 --text 'こんにちは。'
```

### Load an individual training export

You can keep multiple [inference exports](https://github.com/Aratako/Irodori-TTS/blob/main/convert_checkpoint_to_safetensors.py) together. A single file can share the tokenizer in the parent directory.

```text
experiment/
  checkpoints/
    step-12000.safetensors
    step-14000.safetensors
  tokenizer/
    tokenizer.json
    tokenizer_config.json
```

```sh
irodori doctor --model studio=./experiment/checkpoints/step-12000.safetensors
irodori speak --model studio=./experiment/checkpoints/step-12000.safetensors \
  --text 'また明日。' --out audition.wav
```

The loader recognizes common `model.`, `module.` and `_orig_mod.` wrappers. If encoder settings are absent from the export, put the matching ModernBERT `text_encoder_config.json` next to it. Its vocabulary may describe the base tokens or include the exported control tokens. Keep the actual attention and position settings used during training. See [configuration sources](Compatibility.md#checkpoint-layout).

## Choose a tokenizer

Follow the [upstream directory layout](https://github.com/Aratako/Irodori-TTS/blob/main/irodori_tts/checkpoint.py) or supply `--tokenizer DIR`. This is useful when a nearby folder contains a different vocabulary. In Swift set `EngineOptions.tokenizer`.

```sh
irodori speak --model studio=./experiment/checkpoints/step-12000.safetensors \
  --tokenizer ./experiment/tokenizer --dtype fp16 --text 'また明日。'
```

## Choose runtime precision

For the original model in `models/fp32`, select the folder and request FP16 in memory.

```sh
irodori info --model-id fp32 --dtype fp16
irodori speak --model-id fp32 --dtype fp16 --text 'おはようございます。'
```

Look for `"precision": "fp32"` **inside** `assets` and `"precision": "fp16"` **at the top level**. The first reports the file's input projection type. The second reports the runtime weights. A generated clip records `metrics.precision`. The source file stays intact.

- `--model-id` selects the checkpoint by name. `--dtype` applies to the selected weights. Omit `--dtype` to preserve FP32 or FP16.
- Preconverted FP16 saves disk space and can reduce peak load memory. For BF16 storage, [choose an explicit dtype](Compatibility.md#precision).
- In Swift, use [model URLs and dtype](../Swift/Inference.md#choose-the-model-and-decoder).

## Load a PEFT adapter

Point `--adapter` at the directory with the two PEFT files. Choose the alias with `--lora`. The base model is loaded separately.

```sh
irodori speak --adapter role=./my-lora --lora role --text 'おかえり。'
```

Register multiple aliases for line-by-line switching. Leave the third line without an alias to hear the unmodified model.

```sh
printf '%s\n' \
  '{"text":"おはよう。","adapter":"alice"}' \
  '{"text":"今日もいい天気ですね。","adapter":"bob"}' \
  '{"text":"それでは、出発です。"}' |
  irodori batch --adapter alice=./alice-lora --adapter bob=./bob-lora --input -
```

MCP uses aliases registered on the server. In Swift supply an `adapters` dictionary. See [voice rules](../Reference/Voices.md) for speaker inheritance and references.

## Label custom assets for jobs

A [recording plan](../Reference/RecordingJobs.md#versioning-and-recovery) uses revision labels for the large files. The commands assume the documented revisions for discovered `fp16` and `fp32` folders. Other discovered names use `local`. An explicit `--model`, `--codec` or `--encoder` defaults its label to `local`. The tokenizer follows the model unless given its own path or revision.

Set `--model-revision studio=step-12000` for a named target. Repeat with a distinct ID per revision, or use a bare label for the default model. For a path registration, pass `revision` in `irodori_register_model` or `--revision` in `irodori register-model`. The result identifies this revision as `model_revision`. Use `label` or `--label` for a separate human-readable display name. A display name can change without affecting IDs or recording jobs.

Pass `--model-revision`, `--tokenizer-revision`, `--decoder-revision` and `--encoder-revision` for the assets you replace, including replacements under the default paths. Use stable labels such as a release or training step. They are recorded locally. They never trigger a download or a weight scan. The service also checks file identity, size and modification time to catch common replacements. Preserve the original file for any pending jobs.

## Diagnose a failed load

| Symptom | Next check |
|---|---|
| Missing configuration | Check the [file layout](Compatibility.md#checkpoint-layout). Restore the encoder config from the export or training setup. |
| Missing tokenizer or unexpected pronunciation | Check the resolved tokenizer with `doctor`. Verify that the vocabulary and special tokens match. |
| Wrong projection or sampler | Confirm v5 Small RF. A dtype change cannot convert MF or PDD into RF. |
| Inspection succeeds but loading fails | Inspection checks the header. Try one line without an adapter and verify a complete set of compatible weights. |
| Unmatched pair, slot or duration error | Export one [supported PEFT adapter](Compatibility.md#adapters) with all pairs and the full saved duration head when configured. |
| Only longer clips fail | Check the 768-wide graph, the shared weight source and any links into the download cache. Try an [independent copy](Setup.md#keep-an-independent-copy). |

[CLI synthesis](../CLI/Synthesis.md) · [MCP configuration](../MCP/GettingStarted.md) · [Swift deployment](../Swift/Deployment.md)
