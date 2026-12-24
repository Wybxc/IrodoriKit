import Foundation
import IrodoriKit

/// Server-owned names and an optional directory of local checkpoints.
/// Directory discovery reads names, never the bodies of the weight files.
public struct ServiceModels: Sendable {
    let base: ServiceConfiguration
    public let defaultID: String?
    private let directory: URL?
    private let revisions: [String: String]
    private var bindings: [String: ServiceConfiguration]
    // Presentation belongs to the shared catalog, outside job and model identity.
    private(set) var labels = [String: String]()
    // Read-only inventory observations are disposable. Only bindings reserve
    // an ID or keep a missing checkpoint visible in the catalog.
    private var observations = [String: ServiceConfiguration]()

    public init(_ configuration: ServiceConfiguration) {
        base = configuration
        defaultID = configuration.modelID
        bindings = [configuration.modelID: configuration]
        directory = nil
        revisions = [:]
    }

    /// All targets inherit the base codec, optional tokenizer override, voice
    /// registrations and service policy. A nil default requires explicit selection.
    public init(base: ServiceConfiguration, named: [String: URL], directory: URL? = nil,
                defaultID: String? = nil, revisions: [String: String] = [:]) throws {
        self.base = base
        self.defaultID = defaultID
        self.directory = directory?.standardizedFileURL
        self.revisions = revisions
        bindings = [:]
        for id in Array(named.keys) + [defaultID].compactMap({ $0 }) + Array(revisions.keys) {
            guard Self.validName(id) else { throw JobIssue("Invalid model ID: \(id)") }
        }
        for (id, url) in named {
            bindings[id] = try base.binding(id, model: url, revision: revisions[id] ?? "local")
        }
        if let defaultID, bindings[defaultID] == nil, discovered(defaultID) == nil {
            throw JobIssue("Unknown default model: \(defaultID)")
        }
    }

    private static func validName(_ name: String) -> Bool {
        (1...128).contains(name.utf8.count) && !name.hasPrefix(".") &&
            name.allSatisfy { $0.isLetter || $0.isNumber || "-_.".contains($0) }
    }

    private func discovered(_ name: String) -> URL? {
        guard let directory, Self.validName(name) else { return nil }
        let folder = directory.appending(path: name, directoryHint: .isDirectory)
        let file = folder.appending(path: "model.safetensors")
        guard FileManager.default.isReadableFile(atPath: file.path) else { return nil }
        return folder
    }

    public var ids: [String] {
        var names = Set(bindings.keys)
        if let directory, let children = try? FileManager.default.contentsOfDirectory(atPath: directory.path) {
            for name in children where discovered(name) != nil { names.insert(name) }
        }
        return names.sorted()
    }

    public func resolve(_ requested: String? = nil) throws -> ServiceConfiguration {
        guard let id = requested ?? defaultID else {
            throw selectionIssue("Specify model_id.")
        }
        if let bound = bindings[id] { return bound }
        if let folder = discovered(id) {
            return try base.binding(id, model: folder, revision: revisions[id] ?? "local")
        }
        throw selectionIssue("Unknown model_id: \(id).")
    }

    private func selectionIssue(_ message: String) -> JobIssue {
        let names = ids
        let hint = names.isEmpty ? "No models registered. Register a local checkpoint path first."
            : "Available models: \(names.joined(separator: ", "))"
        return JobIssue("\(message) \(hint)")
    }

    /// Keep the path to the snapshot, even if model.safetensors is a symlink
    /// into a blob store. Sibling tokenizer and configuration files live there.
    private func local(_ url: URL, revision: String) throws -> ServiceConfiguration {
        guard url.isFileURL, !revision.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw JobIssue("Expected a local model and nonempty revision")
        }
        let file = url.standardizedFileURL
        let model = file.lastPathComponent == "model.safetensors" ? file.deletingLastPathComponent() : file
        let path = model.path
        let id = "path:" + (try JobJSON.key([path, revision])).prefix(24)
        if let bound = bindings[id] {
            guard bound.sourcePath == path, bound.modelRevision == revision else {
                throw JobIssue("A model ID cannot be rebound to a different checkpoint")
            }
            return bound
        }
        return try base.binding(id, model: model, revision: revision, sourcePath: path)
    }

    mutating func inspect(_ id: String?) throws -> ServiceConfiguration {
        if let name = id ?? defaultID, let cached = observations[name] {
            if cached.matches(nil) { return cached }
            observations[name] = nil
        }
        let target = try resolve(id)
        try target.checkCheckpoint()
        if bindings[target.modelID] == nil { observations[target.modelID] = target }
        return target
    }

    /// Inspect a new discovery before accepting work. A half-written file
    /// or rejected request must leave the name available for the next export.
    mutating func target(_ id: String?) throws -> ServiceConfiguration {
        let target = try inspect(id)
        if bindings[target.modelID] == nil {
            _ = try target.checkedAssets("Cannot use model \(target.modelID)")
        }
        return target
    }

    mutating func summaries() -> [ModelSummary] {
        let names = ids
        let present = Set(names)
        observations = observations.filter { present.contains($0.key) }
        return names.map { id in
            do {
                let model = try inspect(id)
                let header = model.checkpoint
                let issue = header.issue ?? header.missing.first.map { "Missing " + $0 }
                return ModelSummary(modelID: id, revision: model.modelRevision,
                                    generator: header.generator, samplingSteps: header.samplingSteps, label: labels[id],
                                    version: header.modelVersion, precision: model.precision(for: header), issue: issue)
            } catch {
                let revision = bindings[id]?.modelRevision ?? revisions[id] ?? "local"
                return ModelSummary(modelID: id, revision: revision, generator: nil, samplingSteps: nil, label: labels[id],
                                    version: nil, precision: nil, issue: error.localizedDescription)
            }
        }
    }

    /// Register only after the header and required local assets pass inspection.
    /// This path never touches the engine slot, queue or idle timer.
    mutating func register(_ url: URL, revision: String, label: String?) throws -> (ServiceConfiguration, AssetReport) {
        let label = label?.trimmingCharacters(in: .whitespacesAndNewlines)
        if label?.isEmpty == true { throw JobIssue("Expected a nonblank model label") }
        let target = try local(url, revision: revision)
        try target.checkCheckpoint()
        let report = try target.checkedAssets("Cannot register model")
        remember(target)
        if let label { labels[target.modelID] = label }
        return (target, report)
    }

    mutating func remember(_ target: ServiceConfiguration) {
        observations[target.modelID] = nil
        if bindings[target.modelID] == nil { bindings[target.modelID] = target }
    }

    /// Named jobs must keep their original binding. For a legacy plan lacking
    /// an ID only a unique match is safe, even if a new default was configured.
    func restore(_ plan: JobPlan) throws -> ServiceConfiguration? {
        let saved = plan.configuration
        let candidates: [ServiceConfiguration]
        if let path = plan.modelPath {
            guard path.hasPrefix("/"), saved.modelID != nil else { return nil }
            guard let target = try? local(URL(fileURLWithPath: path), revision: saved.modelRevision),
                  target.modelID == saved.modelID else { return nil }
            candidates = [target]
        } else if let id = saved.modelID {
            guard let target = try? resolve(id) else { return nil }
            candidates = [target]
        } else {
            candidates = ids.compactMap { try? resolve($0) }
        }
        var match: ServiceConfiguration?
        let lines = plan.items.map(\.source)
        for target in candidates {
            guard target.matches(plan.checkpointStamp) else { continue }
            if saved.modelVersion != nil, target.missingEngineAsset(in: target.assets) != nil { continue }
            let current = try JobConfiguration(options: target, lines: lines)
            guard saved.matches(current) else { continue }
            guard match == nil else { return nil }
            match = target
        }
        return match
    }
}
