# Make your first WAV

You need an Apple Silicon Mac running macOS 15 or later, [Homebrew](https://brew.sh/) and about 3 GB of free space for the default voice model and decoder. Allow extra space for Homebrew dependencies and recordings. You can run the commands from any directory.

[Upgrade an installation](Installation.md#upgrade-the-commands) · [Install without Homebrew](Installation.md#release-archive) · [Use files you already have](../Models/Setup.md#i-have-local-files)

## Install the commands

```sh
brew install wybxc/tap/irodorikit
irodori --version
```

Check that the command prints `0.5.0`. Homebrew installs `irodori` and `irodori-mcp` together. The commands run without Xcode.

## Prepare the default assets

**Decoder availability.** The 0.6 Homebrew formula and full archive include the [standard 48 kHz decoder](https://huggingface.co/wybxc/IrodoriKit-DACVAE-CoreML). The currently published 0.5.0 requires [one extra setup step](../Models/Setup.md#get-the-standard-decoder). Source builds and runtime-only downloads can use the same standalone asset.

Choose a [checkpoint and tokenizer](../Models/Setup.md#get-the-fp16-model-and-tokenizer). The following downloads the FP16 speech model without Python or the Hugging Face CLI. Review the [upstream terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) before use.

```sh
MODEL="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models/fp16"
BASE=https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16/resolve/9979d5f4ee39f402815b32dd55e334a848c206bb
mkdir -p "$MODEL/tokenizer"
for file in config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json; do
  curl -fL --retry 3 "$BASE/$file" -o "$MODEL/$file" || break
done
```

You only need this step once. Run `irodori doctor` and look for `Required files found`. If a folder already exists, check it before downloading again. [Find missing files](../Models/Setup.md#check-the-installation).

## Speak and listen

```sh
irodori speak --text 'こんにちは！' --play
```

The first run can take longer while the model loads. Listen for the greeting. In the JSON output, `files[0].path` gives the full path to the saved WAV. The WAV remains available if playback fails.

## Find the recording

By default the command saves recordings under `~/Library/Application Support/IrodoriKit/artifacts/`. To save an extra copy in the current directory, use a new filename.

```sh
irodori speak --text 'おはようございます。' --out greeting.wav
```

Open `greeting.wav` in Finder or a media player. Expect a mono, 48 kHz, 16-bit PCM file. If the command cannot find the model in a new terminal, [check which data directory it is using](../Models/Setup.md#where-the-commands-look).

## Next steps

[Direct a voice and correct a reading](Synthesis.md) · [Record a scene with two speakers](Recording.md) · [Look up a flag](Reference.md) · [All guides](../README.md)
