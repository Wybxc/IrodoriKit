// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "IrodoriKit",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "IrodoriKit", targets: ["IrodoriKit"]),
        .library(name: "IrodoriJobs", targets: ["IrodoriJobs"]),
        .executable(name: "irodori", targets: ["IrodoriCLI"]),
        .executable(name: "irodori-bench", targets: ["IrodoriBenchmark"]),
        .executable(name: "irodori-mcp", targets: ["IrodoriMCP"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", .upToNextMinor(from: "0.33.0")),
        .package(url: "https://github.com/huggingface/swift-transformers.git", .upToNextMinor(from: "1.4.0")),
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk.git", .upToNextMinor(from: "1.0.0")),
    ],
    targets: [
        .target(name: "IrodoriKit", dependencies: [
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "Hub", package: "swift-transformers"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
        .target(name: "IrodoriJobs", dependencies: ["IrodoriKit"]),
        .target(name: "IrodoriCommand", dependencies: ["IrodoriKit", "IrodoriJobs"],
                path: "Sources/IrodoriCLI/Command"),
        .executableTarget(name: "IrodoriCLI", dependencies: [
            "IrodoriCommand", "IrodoriKit", "IrodoriJobs", .product(name: "MCP", package: "swift-sdk"),
        ], exclude: ["Command"]),
        .executableTarget(name: "IrodoriBenchmark", dependencies: ["IrodoriCommand", "IrodoriKit"],
                          path: "Benchmarks",
                          exclude: ["lines.json", "twins.json", "short-long.json", "long-short.json", "README.md"],
                          sources: ["main.swift"]),
        .executableTarget(name: "IrodoriMCP", dependencies: [
            "IrodoriCommand", "IrodoriKit", "IrodoriJobs", .product(name: "MCP", package: "swift-sdk"),
        ]),
        .testTarget(name: "IrodoriKitTests", dependencies: [
            "IrodoriKit", .product(name: "MLX", package: "mlx-swift"),
        ]),
        .testTarget(name: "IrodoriJobsTests", dependencies: ["IrodoriJobs", "IrodoriKit"]),
    ]
)
