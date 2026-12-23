// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "IrodoriKit",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "IrodoriKit", targets: ["IrodoriKit"]),
        .executable(name: "irodori", targets: ["IrodoriCLI"]),
        .executable(name: "irodori-bench", targets: ["IrodoriBenchmark"]),
        .executable(name: "irodori-mcp", targets: ["IrodoriMCP"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift.git", exact: "0.33.0"),
        .package(url: "https://github.com/huggingface/swift-transformers.git", exact: "1.4.0"),
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk.git", exact: "1.0.0"),
    ],
    targets: [
        .target(name: "IrodoriKit", dependencies: [
            .product(name: "MLX", package: "mlx-swift"),
            .product(name: "MLXNN", package: "mlx-swift"),
            .product(name: "Hub", package: "swift-transformers"),
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
        .target(name: "IrodoriCommand", dependencies: ["IrodoriKit"]),
        .executableTarget(name: "IrodoriCLI", dependencies: [
            "IrodoriCommand", "IrodoriKit", .product(name: "MCP", package: "swift-sdk"),
        ]),
        .executableTarget(name: "IrodoriBenchmark", dependencies: ["IrodoriCommand", "IrodoriKit"],
                          path: "Benchmarks",
                          exclude: ["lines.json", "twins.json", "short-long.json", "long-short.json", "README.md"],
                          sources: ["main.swift"]),
        .executableTarget(name: "IrodoriMCP", dependencies: [
            "IrodoriCommand", "IrodoriKit", .product(name: "MCP", package: "swift-sdk"),
        ]),
        .testTarget(name: "IrodoriKitTests", dependencies: [
            "IrodoriKit", "IrodoriCommand", .product(name: "MLX", package: "mlx-swift"),
        ]),
    ]
)
