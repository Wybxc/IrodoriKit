// swift-tools-version: 6.3
import PackageDescription

let package = Package(
    name: "IrodoriExample",
    platforms: [.macOS(.v15)],
    dependencies: [
        .package(name: "IrodoriKit", path: "../.."),
    ],
    targets: [
        .executableTarget(name: "IrodoriExample", dependencies: [
            .product(name: "IrodoriKit", package: "IrodoriKit"),
            .product(name: "IrodoriJobs", package: "IrodoriKit"),
        ]),
    ]
)
