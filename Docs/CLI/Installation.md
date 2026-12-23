# Install or upgrade the Mac commands

Both commands require Apple Silicon and macOS 15 or later. [Homebrew quick start](GettingStarted.md) is the shortest route. The [formula](https://github.com/Wybxc/homebrew-tap/blob/main/Formula/irodorikit.rb) and the archive below ship the same executables.

## Upgrade from 0.2

Finish pending recording jobs with their original version first. Completed WAVs and manifests stay readable. See [job recovery](../Reference/RecordingJobs.md#versioning-and-recovery).

```sh
brew upgrade wybxc/tap/irodorikit
irodori --version
```

If you used `IRODORI_HOME` or explicit paths, keep those settings. Version 0.3 defaults to `~/Library/Application Support/IrodoriKit`, including when launched from a different directory.

To keep using a folder that already contains `models/` and `artifacts/`, open Terminal in that folder and run the following.

```sh
export IRODORI_HOME="$PWD"
irodori doctor
```

Use the same absolute root in future shells. For an [MCP host](../MCP/GettingStarted.md#use-another-model-directory) launched outside the shell, configure absolute paths there too. No file move or new download is required.

## Release archive

Download the arm64 archive and matching SHA-256 file from [IrodoriKit 0.3.0](https://github.com/Wybxc/IrodoriKit/releases/tag/v0.3.0). From the download directory, verify the checksum before extracting.

```sh
shasum -a 256 -c IrodoriKit-0.3.0-macos-arm64.tar.gz.sha256
tar -xzf IrodoriKit-0.3.0-macos-arm64.tar.gz
export PATH="$PWD/IrodoriKit-0.3.0/bin:$PATH"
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
