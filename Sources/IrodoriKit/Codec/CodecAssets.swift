import Foundation

public enum AudioDecoder: String, Codable, Sendable {
    case standard
    case fast

    public var codec: CodecSpec {
        switch self { case .standard, .fast: .dacvae }
    }
    public var sampleRate: Int { self == .standard ? codec.sampleRate : 24_000 }
}

/// The subset of the upstream Core ML snapshots used by the Small runtime.
package enum CodecAssets: String {
    case standard, fast, reference

    package init(_ decoder: AudioDecoder) {
        self = decoder == .standard ? .standard : .fast
    }

    static let smallStage3 = "decoder_stage_3_2d_fixed_w576"

    package func hasSmallStage3(in folder: URL) -> Bool {
        self == .standard && FileManager.default.fileExists(atPath: folder.appending(path: Self.smallStage3 + ".mlmodelc").path)
    }

    private func graphs(in folder: URL) -> [String] {
        hasSmallStage3(in: folder) ? graphs + [Self.smallStage3] : graphs
    }

    static let wide = "decoder_stage_2_2d_fixed_w768"
    private static let narrow = "decoder_stage_2_2d_fixed_w128"
    private static let weights = "weights/weight.bin"
    static let required = ["coremldata.bin", "model.mil", weights]
    static let optional = ["metadata.json", "analytics/coremldata.bin"]

    package var graphs: [String] {
        switch self {
        case .standard: ["decoder_stage_0", "decoder-stage1", Self.narrow, Self.wide, "decoder_stage_3_2d_fixed_w1536"]
        case .fast: ["ANE64", "ANE128"]
        case .reference: ["dacvae_encode_stats"]
        }
    }

    package func manifest(in root: URL) -> URL? {
        guard self == .standard else { return nil }
        let fm = FileManager.default
        let file = root.appending(path: "manifest.json")
        if fm.fileExists(atPath: file.path) { return file }
        guard root.lastPathComponent == "standard" else { return nil }
        let parent = root.deletingLastPathComponent().appending(path: "manifest.json")
        return fm.fileExists(atPath: parent.path) ? parent : nil
    }

    /// Accept a prepared directory, the directory containing the graphs, or a repository snapshot.
    package func folder(in root: URL) -> URL {
        if let file = manifest(in: root) {
            return file.deletingLastPathComponent().appending(path: "standard")
        }
        let grouped = root.appending(path: rawValue)
        if FileManager.default.fileExists(atPath: grouped.appending(path: graphs[0] + ".mlmodelc").path) {
            return grouped
        }
        let nested = root.appending(path: self == .fast ? "ane" : "fp16")
        let first = graphs[0] + ".mlmodelc"
        if self == .reference, root.lastPathComponent == first { return root.deletingLastPathComponent() }
        let fm = FileManager.default
        if !fm.fileExists(atPath: root.appending(path: first).path),
           fm.fileExists(atPath: nested.appending(path: first).path) { return nested }
        return root
    }

    private func source(_ file: String, graph: String, in folder: URL) -> URL {
        let url = folder.appending(path: graph + ".mlmodelc/" + file)
        // The upstream 128 and 768 windows run the same convolutions.
        if graph == Self.wide, file == Self.weights, !FileManager.default.fileExists(atPath: url.path) {
            return folder.appending(path: Self.narrow + ".mlmodelc/" + file)
        }
        return url
    }

    private func usableFile(_ file: URL) -> Bool {
        let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .isReadableKey])
        return values?.isRegularFile == true && values?.isReadable == true && (values?.fileSize ?? 0) > 0
    }

    func missing(in root: URL) -> [String] {
        let folder = folder(in: root)
        var missing = [String]()
        for graph in graphs(in: folder) {
            for file in Self.required {
                let url = source(file, graph: graph, in: folder)
                if !usableFile(url.resolvingSymlinksInPath()) {
                    missing.append(rawValue + "/" + graph + ".mlmodelc/" + file)
                }
            }
        }
        return missing
    }

    /// Materialize only the selected files. A Hub cache snapshot links each file to a blob.
    func copyGraph(_ name: String, from folder: URL, to destination: URL) throws {
        let fm = FileManager.default
        for file in Self.required + Self.optional {
            let url = source(file, graph: name, in: folder)
            if Self.optional.contains(file), !fm.fileExists(atPath: url.path) { continue }
            let source = url.resolvingSymlinksInPath()
            guard usableFile(source) else {
                throw IrodoriTTSError.weights("Missing or empty Core ML file at \(url.path)")
            }
            let target = destination.appending(path: file)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: source, to: target)
        }
    }

    /// Publish a new directory only after every required file has been copied.
    package func prepare(from input: URL, to output: URL) throws {
        let fm = FileManager.default
        let source = folder(in: input)
        let destination = output.standardizedFileURL
        let parent = destination.deletingLastPathComponent()
        guard !fm.fileExists(atPath: destination.path) else {
            throw IrodoriTTSError.weights("Destination exists: \(destination.path). Reuse it or choose a new --output directory.")
        }
        let sourcePath = input.standardizedFileURL.resolvingSymlinksInPath().path
        guard !destination.resolvingSymlinksInPath().path.hasPrefix(sourcePath + "/") else {
            throw IrodoriTTSError.weights("Choose an output directory outside the source")
        }
        let staging = parent.appending(path: ".irodori-" + UUID().uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: staging) }
        for graph in graphs(in: source) {
            try copyGraph(graph, from: source, to: staging.appending(path: graph + ".mlmodelc"))
        }
        try fm.moveItem(at: staging, to: destination)
    }
}
