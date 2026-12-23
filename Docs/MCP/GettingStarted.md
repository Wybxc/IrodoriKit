# Give an agent a local voice

Connect an MCP client that can launch a local **stdio** process. You need an Apple Silicon Mac running macOS 15 or later. The agent will be able to create audio on that Mac. Use a client you trust with your recordings and job history.

## Install the server

```sh
brew install wybxc/tap/irodorikit
command -v irodori-mcp
irodori-mcp --version
```

Keep the path printed by `command -v`. The package contains the server and its Metal resources. [Archive installation](../CLI/Installation.md#release-archive) is also available.

The instructions for the default voice work with 0.3.1. To register models by path or select them per call, [use the development build](../CLI/Installation.md#multi-model-preview) and configure its absolute path below.

## Prepare the model

For a new installation, follow [the default model and decoder setup](../Models/Setup.md#prepare-the-default-assets) once. For existing files, [use their paths](#use-another-model-directory). The server reads local files. You can complete setup without running a CLI synthesis first.

## Configure your client

In your client's MCP configuration, merge the `irodori` entry into the list of servers. Replace the path if your installation differs from this [example](../../Examples/mcp.json).

```json
{
  "mcpServers": {
    "irodori": {
      "command": "/opt/homebrew/bin/irodori-mcp"
    }
  }
}
```

Restart or reconnect the client. It starts the server itself. Leave the process's standard input and output to the client.

## Verify the connection

Ask the agent to call `irodori_info` with `{}`. With the [development preview](../CLI/Installation.md#multi-model-preview), check the following.

1. Expect `service.connection` to be `stdio`. Before first use, `service.loaded_model_id` can be `null`.
2. Find `default_model_id` in `models`. If the default is `null`, [choose or register a model](Models.md) and pass its `model_id` on every synthesis call.
3. Ask for `irodori_info` again with that `model_id`. Check that `assets.missing` is empty and there is no `assets.issue`.

When reconnecting, check `service.active_job_id` and `service.queued_job_ids` in the overview. A restarted server can be finishing an earlier round. Let it finish before a synchronous audition, or [queue a new round](Workflows.md).

On [0.3.1](https://github.com/Wybxc/IrodoriKit/tree/v0.3.1/Docs/MCP), `irodori_info` already includes `connection` and `assets` for the startup model.

If no tools appear, check the absolute executable path and client logs. If the server reports missing files, check [the model directory](../Models/Setup.md#where-the-commands-look) and restart after changing it.

## Generate a first clip

Try this request in the client.

> Use irodori_speak to say こんにちは！ in Japanese. Tell me the saved WAV path and duration.

A tool call for that request can use these arguments.

```json
{"text":"こんにちは！"}
```

Open the path returned in `files[0].path` on the Mac. Audio stays local. The server returns file information and does not start playback.

For a second take, ask the agent to read the [v5 delivery guide](Delivery.md#irodori-tts-v5), say the same greeting in a whisper, then make a [separate giggle](Delivery.md#generate-non-speech-vocal-sounds). Keep the words in the script unchanged.

## Use another model directory

For a running multi-model server, ask the agent to call [`irodori_register_model`](Models.md#register-a-path) with the absolute checkpoint path and an optional `revision`. This works even while another model is rendering. Pass the returned `model_id` when rendering. The model need not be inside the usual data directory.

To make a named model available on every launch, set the server's `args` in `mcpServers`. GUI clients may have a different environment from Terminal. Use absolute paths.

```json
{
  "irodori": {
    "command": "/absolute/path/to/irodori-mcp",
    "args": ["--model", "studio=/absolute/path/to/model.safetensors", "--codec", "/absolute/path/to/decoder"]
  }
}
```

This makes `studio` the default. To offer several models, [register additional names](SharedService.md#register-models).

For an existing directory containing `fp16/` and `standard/` use `["--models", "/absolute/path/to/models"]`. Add `--output` and the absolute recording root when reusing a previous job directory.

[Plan a recording round](Workflows.md) · [Tool arguments](Reference.md) · [Documentation](../README.md)
