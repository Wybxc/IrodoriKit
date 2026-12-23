# Synthesize speech in Swift

Build a small macOS executable that accepts two local paths and writes `hello.wav`. You need an Apple Silicon Mac running macOS 15 or newer, Xcode with Swift 6.3 or newer and the Metal Toolchain. The project uses only the `IrodoriKit` library. It has no dependency on an installed CLI, MCP server or Python runtime.

## Create the package

In a new folder, create the source directory and check your Xcode version.

```sh
mkdir -p Sources/Narration
xcodebuild -version
```

Save this manifest as `Package.swift` at the root of the new folder.

```swift
// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "Narration",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/Wybxc/IrodoriKit.git", .upToNextMinor(from: "0.3.1")),
    ],
    targets: [
        .executableTarget(name: "Narration", dependencies: [
            .product(name: "IrodoriKit", package: "IrodoriKit"),
        ]),
    ]
)
```

## Include the Metal settings

Save [MLX.xcconfig](../../Config/MLX.xcconfig) beside `Package.swift`. For the published version you can fetch the file directly.

```sh
curl -fL https://raw.githubusercontent.com/Wybxc/IrodoriKit/v0.3.1/Config/MLX.xcconfig \
  -o MLX.xcconfig
```

Use Xcode to compile the shaders and include the resource bundle. Pass the configuration to the whole build so it also applies to the Cmlx dependency.

## Create the engine

Save this file as `Sources/Narration/main.swift`. The caller chooses the model, codec and output path.

```swift
import Foundation
import IrodoriKit

guard CommandLine.arguments.count == 3 else {
    print("Usage: Narration MODEL CODEC")
    exit(1)
}

let model = URL(fileURLWithPath: CommandLine.arguments[1])
let codec = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
let options = EngineOptions(model: model, codec: codec)
let engine = try await IrodoriEngine(options)
let speech = try await engine.synthesize(.init(text: "こんにちは。", seed: 42))
let output = URL(fileURLWithPath: "hello.wav")
try speech.wav().write(to: output, options: .withoutOverwriting)
print(output.path, speech.sampleRate, speech.duration)
```

## Run the example

Use an existing v5 Small checkpoint with its tokenizer and a standard Core ML decoder. If you need files, [prepare the two app directories](../Models/Setup.md#use-an-application-folder) in this project. The decoder can be an unmodified upstream snapshot.

```sh
xcodebuild build -scheme Narration -configuration Release \
  -destination 'platform=macOS,arch=arm64' -derivedDataPath .build/xcode \
  -xcconfig MLX.xcconfig CODE_SIGNING_ALLOWED=NO
```

Adjust the arguments for your own files. Run from a directory where `hello.wav` does not already exist.

```sh
.build/xcode/Build/Products/Release/Narration "$PWD/Assets/model" "$PWD/Assets/codec"
afinfo hello.wav
```

Expect the saved path, sample rate `48000` and a positive duration. Open `hello.wav` to hear the greeting. To repeat the test, choose a new output path or move the first file. If the build succeeds but the first call cannot load Metal, [check the bundle](Deployment.md#find-the-metal-library).

## Where to go next

[Reuse an engine, choose voices and render batches](Inference.md) · [Save takes and recover work](RecordingJobs.md) · [Ship an app](Deployment.md) · [Standalone example package](../../Examples/SwiftClient)
