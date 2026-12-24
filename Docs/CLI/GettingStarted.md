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

For a first installation, run the following in Terminal. The external [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) downloads the [FP16 speech model](https://huggingface.co/mlx-community/Irodori-TTS-v5-Small-fp16) and [48 kHz decoder](https://huggingface.co/AILogDev/Irodori-TTS-v5-Small-MF-CoreML). Review the [model terms](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) before use. If one part is already installed, [prepare just the missing files](../Models/Setup.md).

```sh
brew install hf
MODELS="${IRODORI_HOME:-$HOME/Library/Application Support/IrodoriKit}/models"
hf download mlx-community/Irodori-TTS-v5-Small-fp16 \
  --revision 9979d5f4ee39f402815b32dd55e334a848c206bb \
  config.json model.safetensors tokenizer/tokenizer.json tokenizer/tokenizer_config.json \
  --local-dir "$MODELS/fp16"

CODEC_SOURCE="$(hf download AILogDev/Irodori-TTS-v5-Small-MF-CoreML \
  --revision v0.1.0 --include 'fp16/decoder*.mlmodelc/*' --quiet)"
irodori prepare decoder --input "$CODEC_SOURCE"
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
