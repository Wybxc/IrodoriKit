# Install or upgrade the Mac commands

Both commands require Apple Silicon and macOS 15 or later. [Homebrew quick start](GettingStarted.md) is the shortest route. The [formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) and the archive below ship the same executables.

## Choose a package

- **Homebrew** — `brew install wybxc/tap/irodorikit`. The 0.7 formula installs the [pinned standard decoder](../Models/Setup.md#get-the-standard-decoder) under `libexec/assets/decoder`. Upgrades and uninstall manage it with the keg. No files are copied to your home directory.
- **Manual** — choose the full arm64 archive for the same decoder, or the smaller runtime archive for your own graphs. Both include the two commands and MLX resources.

All versions need a separate speech checkpoint and tokenizer.

## Upgrade the commands

Finish pending recording jobs with their original version first. Completed WAVs and manifests stay readable. See [job recovery](../Reference/RecordingJobs.md#versioning-and-recovery).

```sh
brew update
brew upgrade wybxc/tap/irodorikit
irodori-mcp --version
irodori --version
```

Restart any MCP clients and shared services so they use the new binary. Keep the same data directory, model files and voice registrations. Confirm `irodori --version` and `irodori-mcp --version` both print `0.7.0`.

### Upgrade from 0.6.0

The decoder package is unchanged. Finish pending jobs before upgrading. Version 0.7 requires [job schema 2](../Reference/RecordingJobs.md#versioning-and-recovery) and skips older jobs during recovery. To regenerate a recording, submit the original script with a fresh request ID. CLI and MCP line fields are unchanged. Swift apps should [update voice sources](../Swift/Inference.md#voice-sources-and-continuation).

### Upgrade from 0.5.0

Keep your checkpoint folders. `--models` now controls checkpoint discovery only. Pass `--codec /old/models/standard` to keep using old graphs or use the bundled decoder. For existing optional components, pass `--encoder /old/models/reference` or `--decoder fast --codec /old/models/fast`. Run `irodori info` and `irodori doctor` after the switch.

### Upgrade from 0.4.0

Existing RF checkpoints and decoders work unchanged. To try a faster generator, [set up a distilled checkpoint](../Models/Setup.md#run-a-distilled-model). The standard RF pipeline now groups compatible pairs. Use `--micro-batch 1` for [independent sampling](../Internals/Scheduling.md#what-survives-a-restart). Fixed seeds can sound different across versions.

### Upgrade from 0.3.1

Through 0.5.0 the standard `models/fp16` and `models/standard` layout works without flags. Keep your checkpoints, tokenizers and Core ML graphs. For custom models, update scripts and MCP launch arguments before restarting.

| On 0.3.1 | On 0.4.0 |
|---|---|
| `--model /path/to/export` | `--model studio=/path/to/export`. A single explicit name becomes the default. |
| `--precision fp32` on a synthesis command | `--model-id fp32` for the installed folder. Use `--default-model fp32` at server startup. |
| `--models DIR` for the standard layout | `--models DIR` also discovers checkpoint subfolders. Check `irodori info` for the available IDs. |
| `irodori info` for paths and precision | `irodori info --model-id fp16` or another listed ID |
| `irodori_info({})` for startup model details | Read `service`, `models` and `default_model_id` first. Pass `model_id` for [model details](../MCP/Reference.md#inventory-fields). |

Keep using `--dtype` to cast weights in memory. To try a different checkpoint without restarting, [register a local path](../MCP/Models.md#register-a-path) and pass the returned ID on each request. Check for `irodori_register_model` in `tools/list` first. A 0.3.1 server can ignore `model_id` and render with its startup model.

For [Swift apps](../Swift/RecordingJobs.md#use-multiple-checkpoints), update the package requirement to the 0.4 line. Read shared state from `info.service` and call `try await service.info(modelID: id)` for a checkpoint's assets and precision. The single-model `InferenceService(config)` initializer is still available.

Schema 1 recordings remain readable. Replaying an accepted request can recover its receipt, but unfinished rendering and retries still require the original runtime. This also applies to jobs created with a `0.4.0-dev` build.

### Upgrade from 0.3.0

Existing models, decoder graphs and completed recordings can stay where they are. No new download or model conversion is needed. Use [model setup](../Models/Setup.md) if an older `irodori doctor` report points to a retired page. Also apply the [0.3.1 migration steps](#upgrade-from-031) above.

If you need to finish or retry work from 0.3.0, keep that runtime available for the job. The [job configuration](../Reference/RecordingJobs.md#versioning-and-recovery) records the runtime version even for patch releases. Start new recordings with fresh request IDs.

### Upgrade from 0.2

If you used `IRODORI_HOME` or explicit paths, keep those settings. Since 0.3 the default root is `~/Library/Application Support/IrodoriKit`, including when launched from a different directory.

To keep using a folder that already contains `models/` and `artifacts/`, open Terminal in that folder and run the following.

```sh
export IRODORI_HOME="$PWD"
irodori doctor
```

Use the same absolute root in future shells. For an [MCP host](../MCP/GettingStarted.md#use-another-model-directory) launched outside the shell, configure absolute paths there too. No file move or new download is required.

If you pass model flags, also review the [0.4.0 changes](#upgrade-from-031).

## Release archive

From [v0.7.0](https://github.com/Wybxc/IrodoriKit/releases/tag/v0.7.0), download the full archive and its matching SHA-256 sidecar. Substitute the downloaded version. Move the entire folder together. Symlinks to either command work from other directories.

```sh
VERSION=0.7.0
FILE="IrodoriKit-$VERSION-macos-arm64-full.tar.gz"
shasum -a 256 -c "$FILE.sha256" && tar -xzf "$FILE"
"./IrodoriKit-$VERSION/bin/irodori" info
```

For a runtime-only package, omit `-full` and [install or supply a decoder](../Models/Setup.md#get-the-standard-decoder).

To use both commands in this shell, run `export PATH="$PWD/IrodoriKit-$VERSION/bin:$PATH"`. Keep the complete `bin` folder, including the bundles and relative `mlx.metallib` link. The `PATH` change lasts for this shell. Add that directory to your usual path or configure the full executable path in your client.

The binaries are ad hoc signed and have no Apple notarization. If your Mac restricts downloaded executables, [build the commands from source](../../CONTRIBUTING.md#build) under your local policy.

## Check which copy is running

```sh
uname -m
sw_vers -productVersion
type -a irodori irodori-mcp
irodori --version
irodori-mcp --version
```

If `register-model` is missing, check for an old archive or source build earlier on `PATH`. If synthesis reports a missing `default.metallib`, restore the matching `bin` folder or reinstall the formula. A separate MLX installation cannot provide this bundle.

Continue with [local model setup](../Models/Setup.md) or [connect an agent](../MCP/GettingStarted.md).
