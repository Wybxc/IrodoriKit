import Foundation

// Standalone Core ML check. Pass a second, upstream folder to measure all
// four paths. One argument is enough to check a packaged asset in CI.
@main enum DecoderProbe {
    static func compare(_ reference: [Float], _ actual: [Float], minimumDB: Double) -> Double {
        precondition(reference.count == actual.count)
        var energy = 0.0, error = 0.0
        for (x, y) in zip(reference, actual) {
            energy += Double(x) * Double(x)
            error += pow(Double(x - y), 2)
        }
        let db = 10 * log10(energy / error)
        precondition(energy.isFinite && energy > 0 && error.isFinite && db >= minimumDB, "SNR \(db) dB")
        return db
    }

    static func main() throws {
        let args = CommandLine.arguments
        let folder = CodecAssets.standard.folder(in: URL(fileURLWithPath: args[1]))
        precondition(CodecAssets.standard.hasSmallStage3(in: folder))
        let fm = FileManager.default
        let wide = fm.temporaryDirectory.appending(path: UUID().uuidString)
        try fm.createDirectory(at: wide, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: wide) }
        // Keep optimized Stages 1/2 identical while isolating the window change.
        for name in CodecAssets.standard.graphs {
            let graph = name + ".mlmodelc"
            try fm.createSymbolicLink(at: wide.appending(path: graph), withDestinationURL: folder.appending(path: graph))
        }
        let baseline = args.count > 2 ? CodecAssets.standard.folder(in: URL(fileURLWithPath: args[2])) : nil
        var paths = [try StandardDecoder(folder: wide), try StandardDecoder(folder: folder),
                     try StandardDecoder(folder: folder, gpuFraction: 0.4)]
        if let baseline { paths.append(try StandardDecoder(folder: baseline)) }
        let pairs = args.count > 3 ? Int(args[3])! : 1
        precondition(pairs > 0)
        print("frames,pair,original_ms,polyphase_ms,small_ms,split_ms,polyphase_db,window_db,split_db,seam_peak,seam_jump_delta")
        for frames in [13, 23, 24, 25, 26, 63, 64, 100, 125, 769] {
            let input = (0..<frames * 32).map { Float(sin(Double($0) * 0.1)) }
            if frames == 26 {
                // Exercise a cancelled worker group, then reuse its models below.
                let stop = DecoderCancellation()
                stop.cancel()
                do {
                    _ = try paths[2].render(input, cancellation: stop)
                    preconditionFailure("Cancelled decoder returned samples")
                } catch is CancellationError {}
            }
            let widePCM = try paths[0].render(input).samples
            let single = try paths[1].render(input).samples
            let hybrid = try paths[2].render(input)
            let mixed = hybrid.samples
            precondition(single.count == frames * 1920 && hybrid.execution.aneWindows > 0)
            let windowDB = compare(widePCM, single, minimumDB: 45)
            let splitDB = compare(single, mixed, minimumDB: 20)
            var polyDB = ""
            if baseline != nil {
                let original = try paths[3].render(input).samples
                polyDB = String(compare(original, widePCM, minimumDB: 32))
            }
            var peak = 0.0, jump = 0.0
            if frames < 26 {
                precondition(hybrid.execution.gpuWindows == 0 && mixed == single)
            } else {
                let execution = hybrid.execution
                let tail = 1516 * execution.gpuWindows + 10
                precondition(execution.gpuWindows > 0 && execution.gpuSeconds > 0)
                precondition(execution.assignedGPUFraction == Double(tail) / Double(frames * 120))
                let cut = single.count - tail * 16
                for i in (cut-128)..<(cut+128) {
                    peak = max(peak, abs(Double(single[i] - mixed[i])))
                }
                jump = abs(Double((mixed[cut] - mixed[cut-1]) - (single[cut] - single[cut-1])))
                precondition(peak < 0.025 && jump < 0.015, "Seam error \(peak), jump \(jump)")
            }
            for pair in 0..<pairs {
                var ms = Array(repeating: "", count: 4)
                for offset in paths.indices {
                    let index = (offset + pair) % paths.count
                    let start = ProcessInfo.processInfo.systemUptime
                    let result = try paths[index].render(input)
                    ms[index] = String((ProcessInfo.processInfo.systemUptime - start) * 1000)
                    precondition(result.samples.count == single.count)
                }
                print("\(frames),\(pair),\(ms[3]),\(ms[0]),\(ms[1]),\(ms[2]),\(polyDB),\(windowDB),\(splitDB),\(peak),\(jump)")
            }
        }
    }
}
