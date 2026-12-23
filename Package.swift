// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "IrodoriKit",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "IrodoriKit", targets: ["IrodoriKit"]),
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
            .product(name: "Tokenizers", package: "swift-transformers"),
        ]),
        .testTarget(name: "IrodoriKitTests", dependencies: [
            "IrodoriKit", .product(name: "MLX", package: "mlx-swift"),
        ]),
    ]
)
