import Foundation

// Standalone to exercise the actual decoder on the oldest supported macOS
// without needing the current Swift package toolchain, MLX or a checkpoint.
@main enum DecoderProbe {
    static func main() throws {
        let folder = URL(fileURLWithPath: CommandLine.arguments[1]).appending(path: "standard")
        precondition(CodecAssets.standard.hasSmallStage3(in: folder))
        let single = try StandardDecoder(folder: folder)
        let split = try StandardDecoder(folder: folder, gpuFraction: 0.4)
        for frames in [13, 24, 64, 100, 125] {
            let input = (0..<frames * 32).map { Float(sin(Double($0) * 0.1)) }
            let expected = try single.render(input)
            let actual = try split.render(input)
            precondition(actual.count == frames * 1920 && expected.count == actual.count)
            var energy = 0.0, error = 0.0
            for (x, y) in zip(expected, actual) {
                energy += Double(x) * Double(x)
                error += pow(Double(x - y), 2)
            }
            print(frames, energy, error)
            precondition(energy.isFinite && energy > 0 && error < energy * 0.01)
        }
    }
}
