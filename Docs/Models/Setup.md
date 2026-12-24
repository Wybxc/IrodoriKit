# Prepare or reuse local models

For ordinary speech you need a **checkpoint**, its **tokenizer** and a **decoder**. Add a reference encoder only if you use a recording as a voice. All interfaces read files on the Mac. You can obtain them with any external tool.

| What do you have? | Next step |
|---|---|
| PDD4, PDD2 or MeanFlow | [Use the matching sampler](#run-a-distilled-model) |
| A model and a decoder | [Pass the paths directly](#i-have-local-files) |
| A folder with `models/` and `artifacts/` | [Reuse your installation](../CLI/Installation.md#upgrade-from-02) |
| Neither, or just one part | [Prepare the default assets](#prepare-the-default-assets) |
| A Swift project with its own asset directory | [Use an application folder](#use-an-application-folder) |
| A training export or adapter | [Load a custom model](CustomModels.md) |

## I have local files

Point at an [Irodori v5 Small directory](Compatibility.md#generators), an individual `.safetensors` export or an MLX FP16 directory. For the standard decoder, a prepared directory, a snapshot root or its `fp16/` directory all work. There is no prerequisite conversion.

For **Terminal**, substitute your two paths. You can use these outside the data directory. Give the checkpoint a [name](../CLI/Reference.md#model-selection) after `--model`. A single explicit name becomes the default.

```sh
MODEL="/absolute/path/to/Irodori-TTS-v5-Small"
CODEC="/absolute/path/to/decoder-snapshot"
irodori doctor --model "studio=$MODEL" --codec "$CODEC"
irodori speak --model "studio=$MODEL" --codec "$CODEC" --text 'こんにちは。'
```

For **MCP**, [register the checkpoint by path](../MCP/Models.md#register-a-path) in a running multi-model server. Or [register it at launch](../MCP/GettingStarted.md#use-another-model-directory) and set `--codec` for a custom decoder. For **Swift**, pass the two URLs to [EngineOptions](../Swift/GettingStarted.md). If your tokenizer is separate, [point to it explicitly](CustomModels.md#choose-a-tokenizer).

## Prepare the default assets

The CLI and MCP server share this installation. Skip any component you already have. Review the [original model terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) and [decoder source](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML) before downloading. The examples use the external [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Use `brew install hf` if it is missing.

### Get the FP16 model and tokenizer

This downloads about 2.4 GB. The shell variable `MODELS` is only for the download.

```sh
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp16"
```

### Get the standard decoder

Run the whole block in one shell. The first command returns a local snapshot path. The second prepares an independent copy of the five required graphs. The download is about 153 MB.

```sh
CODEC_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/decoder*.mlmodelc/*' --quiet)"
irodori prepare decoder --input "$CODEC_SOURCE"
```

If you already have the snapshot, you can run just `irodori prepare decoder --input /path/to/snapshot`. For a custom destination, pass `--models DIR` to replace the model root or `--output DIR` to name the exact new directory.

### Optimize the standard decoder locally

On main, the upstream snapshot works directly. For faster 48 kHz decoding, run this optional conversion once from the IrodoriKit source checkout on a Mac with Xcode and uv. Use the snapshot above or an existing prepared standard folder as input. Choose a **new** destination.

```sh
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
OPT="$MODELS/standard-optimized"
uv run Examples/optimize_decoder.py --input "$CODEC_SOURCE" --output "$OPT"
irodori doctor --model "studio=$MODELS/fp16" --codec "$OPT"
```

Pass `--codec "$OPT"` to synthesis commands or the MCP server. Swift callers set `EngineOptions.codec` to the output URL. To use this as the default on a fresh install, set the output to `"$MODELS/standard"` **instead of** running the standard prepare command. Reusing `prepare decoder` on the optimized folder preserves all six graphs.

The converter reads the local v0.1.0 FP16 layouts, rewrites Stages 1 and 2 as polyphase convolutions and adds a 576-wide Stage 3 graph. It keeps the original Stage 0 and 1536-wide Stage 3. The original snapshot stays untouched. uv may fetch Python and conversion dependencies once. Inference only needs the compiled directory. Other layouts can still use the regular preparation path. See [when to enable GPU decoding](../Performance/Decoder.md) before changing the default.

Continue to [check the installation](#check-the-installation) or [connect an agent](../MCP/GettingStarted.md#configure-your-client).

## Run a distilled model

Use [IrodoriKit 0.5.0 or later](../CLI/Installation.md) with an existing decoder. If you already have a checkpoint, skip the download. Otherwise choose one repository from the [compatibility matrix](Compatibility.md#generators). Each FP32 checkpoint takes about 4.8 GB on disk.

```sh
MODEL="$HOME/Models/pdd4"
hf download dena-ai/Irodori-TTS-v5-Small-PDD-4step \
  --revision a18e2a2f21398e3b870af86110804d551a6d216c \
  model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODEL"
```

For PDD2 or MeanFlow, change the repository, revision and destination together. With the standard decoder installed in the default location, run from the checkout.

```sh
BIN=.build/xcode/Build/Products/Release
"$BIN/irodori" doctor --model "studio=$MODEL" --dtype fp16
"$BIN/irodori" speak --model "studio=$MODEL" --dtype fp16 --text '明日また会いましょう。'
```

Check the generator and step count in `doctor`. The name `studio` is arbitrary. Omitting `--dtype fp16` retains upstream FP32. Choose the checkpoint to change the step count. For MeanFlow, use a reference recording or an adapter instead of a voice description.

## Use an application folder

A Swift app can supply its own two directories. If you need example files, run these commands in the app project with `hf` available. They put the checkpoint and the upstream decoder snapshot under `Assets/` without installing either IrodoriKit command.

```sh
ASSETS="$PWD/Assets"
hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$ASSETS/model"
hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/decoder*.mlmodelc/*' \
  --local-dir "$ASSETS/codec"
```

Use `Assets/model` and `Assets/codec` in the [Swift starter](../Swift/GettingStarted.md#run-the-example). Keep downloaded files out of source control. The SDK also reads existing local folders.

## Where the commands look

The defaults are under `~/Library/Application Support/IrodoriKit/`. Setting `IRODORI_HOME` changes that root. Explicit paths take priority. Only one checkpoint folder and one decoder are required.

```text
IrodoriKit/
  models/
    fp16/       model.safetensors, config.json, tokenizer/
    fp32/       model.safetensors, tokenizer/
    standard/   five .mlmodelc directories
    fast/       ANE64.mlmodelc, ANE128.mlmodelc
    reference/  dacvae_encode_stats.mlmodelc
  artifacts/    generated WAVs and jobs/
```

`--models DIR` changes the model root and discovers checkpoint folders. `--model ID=PATH` registers a directory or export by name. Use `--tokenizer DIR`, `--codec DIR` and `--encoder DIR` to set individual paths. `--output DIR` on synthesis commands changes where recordings go. A shared service owns these settings for its clients.

## Check the installation

- In Terminal run `irodori doctor` with your model flags. Inspect the displayed paths if a file is missing. Use `irodori info` to list models. For a specific ID, `irodori info --model-id fp16` returns JSON with `assets.missing`, `assets.issue` and the local `paths` map.
- In MCP call `irodori_info` with `{}` for the catalog or specify `model_id` for details. New checkpoint folders can appear while the server runs. If an export is incomplete, query again once the file is ready. Checking the catalog or a folder’s details leaves its contents free to change until first use. For an already bound ID, register replacement weights with a new path or revision. To change a named binding, update its revision and restart the service.
- In Swift use `options.inspect()`. It does not instantiate the networks.

A complete setup has no missing files or configuration issue. Inspection reads the header and checks local dependencies. Run a real synthesis to exercise inference. With the standard decoder, test both a short line and a four-second line to check both stage 2 graph widths. [Check format and precision](Compatibility.md) if that fails.

## Add optional components

### Fast decoder

For 24 kHz output, obtain both windows. Direct users can point `--codec` at the snapshot or its `ane/` folder and select `--decoder fast`.

```sh
FAST_SOURCE="$(hf download AILogDev/Semantic-DACVAE-Japanese-32dim-Fast-Decoder-CoreML \
  --revision v0.1.0 --include 'ane/ANE64.mlmodelc/*' --include 'ane/ANE128.mlmodelc/*' --quiet)"
irodori prepare decoder --type fast --input "$FAST_SOURCE"
irodori speak --decoder fast --text 'こんにちは。'
```

### Reference encoder

Only [reference recordings](../Reference/Voices.md#use-a-recording) need this component. Both decoders share the same encoder.

```sh
ENCODER_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/dacvae_encode_stats.mlmodelc/*' --quiet)"
irodori prepare encoder --input "$ENCODER_SOURCE"
```

A direct path can be the snapshot root, its `fp16/` folder or `dacvae_encode_stats.mlmodelc` itself.

## Keep an independent copy

`prepare` reads local files, follows cache links to their contents and supplies shared weights. It preserves the input and refuses to overwrite an existing destination. For an update, choose a new directory, test it with `--codec` or `--encoder` and then switch paths. Direct use of a linked cache snapshot requires its underlying files to remain available.

If `hf download --quiet` does not return one path, check `hf version` and the quoted patterns. Upgrade `hf` if needed. A partial graph or an empty weight file requires a complete source copy.

[Compatibility](Compatibility.md) · [Custom models](CustomModels.md) · [Documentation](../README.md)

## Run v4.1 Small

[Build main](../../CONTRIBUTING.md#build) and use the existing [standard decoder](#prepare-the-default-assets). With the decoder in its default location, run this from the repository root. The external Hugging Face CLI is only needed if you lack local files.

```sh
BIN=.build/xcode/Build/Products/Release
MODEL="$HOME/Models/Irodori-TTS-v4.1-Small"
hf download Aratako/Irodori-TTS-v4.1-Small \
  --revision 2b28324dc263ed5e6638b3cf3dd94c82ead07b4b \
  model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODEL"
"$BIN/irodori" speak --model "legacy=$MODEL" --dtype fp16 \
  --text '🤭こんにちは。' --caption '落ち着いた女性。' --out hello-v41.wav
```

Omit `--dtype fp16` for native precision. For [MF, PDD4 or PDD2](Compatibility.md#v41-small), change the repository, revision and destination together. The checkpoint selects the sampler. For an MLX FP16 export also download the adjacent `config.json`. Keep each export in its own folder.

Use [caption and emoji](../MCP/Delivery.md#irodori-tts-v4) for v4.1. You can combine a caption with reference audio. Keep v5 `voice` and `style` fields out of v4 speaker presets.
