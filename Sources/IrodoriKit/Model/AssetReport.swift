import Foundation

/// A local inventory for explicit inspection. It does not open Core ML graphs
/// or instantiate the neural network. Full shape checks run at engine load.
public struct AssetReport: Codable, Sendable {
    public let missing: [String]
    public let precision: String?
    public let issue: String?
}

extension EngineOptions {
    public func inspect() -> AssetReport {
        var missing = [String]()
        func check(_ root: URL, _ prefix: String, _ files: [String]) {
            for file in files where !FileManager.default.isReadableFile(atPath: root.appending(path: file).path) {
                missing.append(prefix + "/" + file)
            }
        }
        check(model, "model", ["model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"])
        let graphs = decoder == .fast ? ["ANE64", "ANE128"] : [
            "decoder_stage_0", "decoder-stage1", "decoder_stage_2_2d_fixed_w128",
            "decoder_stage_2_2d_fixed_w768", "decoder_stage_3_2d_fixed_w1536",
        ]
        func graph(_ root: URL, _ group: String, _ name: String) {
            let folder = name + ".mlmodelc"
            check(root.appending(path: folder), group + "/" + folder, ["coremldata.bin", "weights/weight.bin"])
        }
        for name in graphs { graph(codec, decoder.rawValue, name) }
        if !references.isEmpty {
            if let referenceEncoder { graph(referenceEncoder, "reference", "dacvae_encode_stats") }
            else { missing.append("reference/dacvae_encode_stats.mlmodelc") }
        }
        guard !missing.contains("model/model.safetensors") else {
            return AssetReport(missing: missing, precision: nil, issue: nil)
        }
        do { return try AssetReport(missing: missing, precision: headerPrecision(), issue: nil) }
        catch { return AssetReport(missing: missing, precision: nil, issue: error.localizedDescription) }
    }

    private func headerPrecision() throws -> String {
        let file = try FileHandle(forReadingFrom: model.appending(path: "model.safetensors"))
        defer { try? file.close() }
        guard let prefix = try file.read(upToCount: 8), prefix.count == 8 else {
            throw IrodoriTTSError.weights("Missing safetensors header")
        }
        let length = prefix.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length > 0, length <= 8 * 1024 * 1024,
              let data = try file.read(upToCount: Int(length)), data.count == length,
              let header = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let input = (header["in_proj.weight"] ?? header["model.in_proj.weight"]) as? [String: Any],
              let dtype = input["dtype"] as? String, ["F16", "F32"].contains(dtype) else {
            throw IrodoriTTSError.weights("Expected original FP32 or MLX FP16 safetensors")
        }
        _ = try IrodoriTTSModel.configuration(at: model, metadata: header["__metadata__"] as? [String: String] ?? [:])
        return dtype == "F16" ? "fp16" : "fp32"
    }
}
