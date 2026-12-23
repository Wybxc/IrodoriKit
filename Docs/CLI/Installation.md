# Install or upgrade the Mac commands

Both commands require Apple Silicon and macOS 15 or later. [Homebrew quick start](GettingStarted.md) is the shortest route. The [formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) and the archive below ship the same executables.

## Upgrade the commands

Finish pending recording jobs with their original version first. Completed WAVs and manifests stay readable. See [job recovery](../Reference/RecordingJobs.md#versioning-and-recovery).

```sh
brew upgrade wybxc/tap/irodorikit
irodori --version
```

Restart any MCP clients and shared services so they use the new binary. Keep the same data directory, model files and voice registrations. Confirm `irodori --version` and `irodori-mcp --version` both print `0.3.1`.

### Upgrade from 0.3.0

Existing models, decoder graphs and completed recordings can stay where they are. No new download or model conversion is needed. Use [model setup](../Models/Setup.md) if an older `irodori doctor` report points to a retired page. The 0.3.1 command prints the new guide's URL when files are missing.

If you need to finish or retry work from 0.3.0, keep that runtime available for the job. The [job configuration](../Reference/RecordingJobs.md#versioning-and-recovery) records the runtime version even for patch releases. Start new recordings with fresh request IDs.

### Upgrade from 0.2

If you used `IRODORI_HOME` or explicit paths, keep those settings. Version 0.3 defaults to `~/Library/Application Support/IrodoriKit`, including when launched from a different directory.

To keep using a folder that already contains `models/` and `artifacts/`, open Terminal in that folder and run the following.

```sh
export IRODORI_HOME="$PWD"
irodori doctor
```

Use the same absolute root in future shells. For an [MCP host](../MCP/GettingStarted.md#use-another-model-directory) launched outside the shell, configure absolute paths there too. No file move or new download is required.

## Multi-model preview

Homebrew and the 0.3.1 archive provide the released commands. To try path registration and per-request model selection, [build both commands from the same checkout](../../CONTRIBUTING.md#build). Verify `irodori --version` and `irodori-mcp --version` print `0.4.0-dev+3`. The build suffix distinguishes this preview from the earlier `0.4.0-dev` commands. When connecting to an existing listener, check for `label` in the `irodori_register_model` input schema in `tools/list`. Set the MCP host's command to the absolute path of that server. Restart any existing shared listener too.

| On 0.3.1 | On the development branch |
|---|---|
| `--model /path/to/export` | `--model studio=/path/to/export` |
| `--precision fp32` | `--model-id fp32` for the installed folder |
| `--models DIR` for the standard layout | `--models DIR` also discovers other checkpoint subfolders |
| A different server process for a different checkpoint | [Register a local path or choose an ID](../MCP/Models.md) within one service |

Use `--dtype` to change the in-memory weight type. [Finish version-bound recordings](../Reference/RecordingJobs.md#versioning-and-recovery) with their original runtime. Use a separate `--output` directory for preview work.

## Release archive

Download the arm64 archive and matching SHA-256 file from [IrodoriKit 0.3.1](https://github.com/Wybxc/IrodoriKit/releases/tag/v0.3.1). From the download directory, verify the checksum before extracting.

```sh
shasum -a 256 -c IrodoriKit-0.3.1-macos-arm64.tar.gz.sha256
tar -xzf IrodoriKit-0.3.1-macos-arm64.tar.gz
export PATH="$PWD/IrodoriKit-0.3.1/bin:$PATH"
irodori --version
```

Keep the complete `bin` folder, including the bundles and relative `mlx.metallib` link. The `PATH` change lasts for this shell. Add that directory to your usual path or configure the full executable path in your client.

The binaries are ad hoc signed and have no Apple notarization. If your Mac restricts downloaded executables, [build the commands from source](../../CONTRIBUTING.md#build) under your local policy.

## Check which copy is running

```sh
uname -m
sw_vers -productVersion
type -a irodori irodori-mcp
irodori --version
irodori-mcp --version
```

If `doctor` or `--play` is missing, check for an old archive or source build earlier on `PATH`. If synthesis reports a missing `default.metallib`, restore the matching `bin` folder or reinstall the formula. A separate MLX installation cannot provide this bundle.

Continue with [local model setup](../Models/Setup.md) or [connect an agent](../MCP/GettingStarted.md).
