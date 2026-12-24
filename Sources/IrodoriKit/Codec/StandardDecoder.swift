// Adapted from Corvelis/irodori-tts-coreml (Apache-2.0). See NOTICE.
// Modified for IrodoriKit: isolated decoder state, model selection and validation.
import CoreML
import Foundation

private struct DecoderSignal {
    let width: Int
    let channels: Int
    // The ANE decoder takes and returns Float16. Narrow the CPU output once,
    // then copy overlapping windows without round-tripping through Float32.
    var data: [Float16]

    init(width: Int, channels: Int) {
        self.width = width
        self.channels = channels
        data = Array(repeating: 0, count: width * channels)
    }

    mutating func copy(from output: MLMultiArray, crop: Int, length: Int, offset: Int) throws {
        let shape = output.shape.map(\.intValue)
        guard shape.count >= 3, shape[0] == 1, shape[1] == channels,
              let last = shape.last, crop + length <= last, offset + length <= width else {
            throw IrodoriTTSError.generation("Invalid DACVAE output shape")
        }
        let strides = output.strides.map(\.intValue)
        let channelStride = strides[1]
        let sampleStride = strides[strides.count - 1]
        let dataWidth = width
        let dataChannels = channels
        try data.withUnsafeMutableBufferPointer { buffer in
            let target = buffer.baseAddress!
            switch output.dataType {
            case .float32:
                let input = output.dataPointer.assumingMemoryBound(to: Float.self)
                for channel in 0..<dataChannels {
                    let row = target + channel * dataWidth + offset
                    let source = input + channel * channelStride + crop * sampleStride
                    for position in 0..<length {
                        row[position] = Float16(source[position * sampleStride])
                    }
                }
            case .float16:
                let input = output.dataPointer.assumingMemoryBound(to: Float16.self)
                for channel in 0..<dataChannels {
                    let row = target + channel * dataWidth + offset
                    let source = input + channel * channelStride + crop * sampleStride
                    if sampleStride == 1 {
                        memcpy(row, source, length * MemoryLayout<Float16>.stride)
                    } else {
                        for position in 0..<length { row[position] = source[position * sampleStride] }
                    }
                }
            default:
                throw IrodoriTTSError.generation("Invalid DACVAE output type")
            }
        }
    }
}

/// The first graph runs two FP32 convolutions. The remaining three
/// stages use tiled FP16 graphs compiled for the Neural Engine.
final class StandardDecoder {
    private let folder: URL
    private let inputModel: MLModel
    // Decoder actor isolation lets successive predictions reuse their backing storage.
    private struct Tile {
        let model: MLModel
        let input: MLMultiArray
        let provider: MLFeatureProvider
        let width: Int
    }
    private var tiles: [String: Tile] = [:]
    private var temporaryGraph: URL?

    init(folder: URL) throws {
        self.folder = folder
        let config = MLModelConfiguration()
        config.computeUnits = .cpuOnly
        inputModel = try MLModel(contentsOf: folder.appending(path: "decoder_stage_0.mlmodelc"), configuration: config)
    }

    deinit {
        if let temporaryGraph { try? FileManager.default.removeItem(at: temporaryGraph) }
    }

    private func graphURL(_ name: String) throws -> URL {
        let graph = folder.appending(path: name + ".mlmodelc")
        let fm = FileManager.default
        guard name == CodecAssets.wide, !fm.fileExists(atPath: graph.appending(path: "weights/weight.bin").path)
        else { return graph }
        // An unprepared snapshot omits the wide graph's shared weights. Keep
        // a private, complete copy only while this decoder is in use.
        if let temporaryGraph { return temporaryGraph }
        let copy = fm.temporaryDirectory.appending(path: UUID().uuidString + ".mlmodelc")
        do {
            try CodecAssets.standard.copyGraph(name, from: folder, to: copy)
            temporaryGraph = copy
            return copy
        } catch {
            try? fm.removeItem(at: copy)
            throw error
        }
    }

    private func tile(_ name: String, channels: Int, width: Int, function: String? = nil) throws -> Tile {
        let key = name + (function ?? "")
        if let cached = tiles[key] { return cached }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        if let function { config.functionName = function }
        let model = try MLModel(contentsOf: graphURL(name), configuration: config)
        guard let constraint = model.modelDescription.inputDescriptionsByName["stage_input"]?.multiArrayConstraint,
              constraint.dataType == .float16 else {
            throw IrodoriTTSError.generation("Invalid DACVAE input shape")
        }
        let shape = [1, channels, 1, width].map(NSNumber.init(value:))
        let input = try MLMultiArray(shape: shape, dataType: .float16)
        let tile = Tile(model: model, input: input, provider: try features(["stage_input": input]), width: width)
        tiles[key] = tile
        return tile
    }

    func render(_ latent: [Float]) throws -> [Float] {
        let frames = latent.count / 32
        guard frames >= 13, frames * 32 == latent.count else {
            throw IrodoriTTSError.generation("Standard decoder requires at least 13 complete frames")
        }
        var first = DecoderSignal(width: frames, channels: 1536)
        // The flexible stage-0 input is capped at 768 frames. Its two
        // convolutions have a combined radius smaller than the halo.
        let width = min(frames, 768)
        var cursor = 0
        while cursor < frames {
            try Task.checkCancellation()
            let left = max(0, min(cursor - 8, frames - width))
            let end = left + width == frames ? frames : left + width - 8
            try autoreleasepool {
                let values = width == frames ? latent : Array(latent[left*32..<(left+width)*32])
                let input = try floatArray([1, width, 32], values: values)
                let result = try inputModel.prediction(from: features(["latent": input]))
                try first.copy(from: tensor(result, "out_0"), crop: cursor - left,
                               length: end - cursor, offset: cursor)
            }
            cursor = end
        }

        let w1 = frames >= 64 ? 64 : (frames >= 24 ? 24 : 13)
        let m1 = try tile("decoder-stage1", channels: 1536, width: w1, function: "f\(w1)")
        let stage1 = try decode(first, with: m1, halo: 5, scale: 12, outputChannels: 768)
        let w2 = frames >= 64 ? 768 : 128
        let m2 = try tile("decoder_stage_2_2d_fixed_w\(w2)", channels: 768, width: w2)
        let stage2 = try decode(stage1, with: m2, halo: 5, scale: 10, outputChannels: 384)
        let m3 = try tile("decoder_stage_3_2d_fixed_w1536", channels: 384, width: 1536)
        return try decode(stage2, with: m3, halo: 10, scale: 16, outputChannels: 1).data.map(Float.init)
    }

    private func decode(_ source: DecoderSignal, with primary: Tile, halo: Int,
                        scale: Int, outputChannels: Int) throws -> DecoderSignal {
        var output = DecoderSignal(width: source.width * scale, channels: outputChannels)
        var start = 0
        var current = primary
        while start < source.width {
            try Task.checkCancellation()
            // Stage 2 can finish a short remainder with the same weights
            // in up to three narrow windows. Keep the full overlap on both sides.
            if current.width == 768 && source.width - start <= 3 * (128 - 2 * halo) {
                current = try tile("decoder_stage_2_2d_fixed_w128", channels: 768, width: 128)
            }
            let width = current.width
            guard width <= source.width, width > 2 * halo else {
                throw IrodoriTTSError.generation("Invalid DACVAE decoder window")
            }
            let input = current.input
            let left = max(0, min(start - halo, source.width - width))
            // Only internal edges need context. Consume the final window once.
            let right = left + width
            let end = right == source.width ? right : right - halo
            let crop = (start - left) * scale
            let count = (end - start) * scale
            try autoreleasepool {
                source.data.withUnsafeBufferPointer { buffer in
                    let inputData = buffer.baseAddress!
                    let destination = input.dataPointer.assumingMemoryBound(to: Float16.self)
                    for channel in 0..<source.channels {
                        memcpy(destination + channel * width, inputData + channel * source.width + left,
                               width * MemoryLayout<Float16>.stride)
                    }
                }
                let prediction = try current.model.prediction(from: current.provider)
                try output.copy(from: tensor(prediction, "stage_output"), crop: crop,
                                length: count, offset: start * scale)
            }
            start = end
        }
        return output
    }
}
