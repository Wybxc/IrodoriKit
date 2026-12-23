// Run with "xcrun swift Scripts/placement.swift [model-root]".
// Inspect the graphs used by the four- and five-second benchmark utterances.
import CoreML
import Foundation

func report(_ url: URL, function: String? = nil, cpu: Bool = false) async throws {
    let config = MLModelConfiguration()
    config.computeUnits = cpu ? .cpuOnly : .cpuAndNeuralEngine
    if let function { config.functionName = function }
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
    guard case let .program(program) = plan.modelStructure else { return }
    for (name, fn) in program.functions.sorted(by: { $0.key < $1.key }) where function == nil || name == function {
        var counts = [String: Int]()
        var costs = [String: Double]()
        var cpuOps = [String]()
        func visit(_ block: MLModelStructure.Program.Block) {
            for op in block.operations {
                let device: String
                switch plan.deviceUsage(for: op)?.preferred {
                case .cpu:
                    device = "CPU"
                    cpuOps.append(op.operatorName)
                case .neuralEngine: device = "ANE"
                case .gpu: device = "GPU"
                default: continue
                }
                counts[device, default: 0] += 1
                if let cost = plan.estimatedCost(of: op) { costs[device, default: 0] += cost.weight }
                for sub in op.blocks { visit(sub) }
            }
        }
        visit(fn.block)
        print(url.lastPathComponent, name)
        for device in counts.keys.sorted() {
            let cost = costs[device].map { String(format: "%.3f", $0) } ?? "n/a"
            print(" ", device, counts[device,default:0], "ops, estimated weight", cost)
        }
        if !cpuOps.isEmpty { print("  CPU ops", cpuOps.joined(separator: ", ")) }
    }
}

let root = URL(fileURLWithPath: CommandLine.arguments.dropFirst().first ?? "models")
let standard = root.appending(path: "standard")
if FileManager.default.fileExists(atPath: standard.path) {
    try await report(standard.appending(path: "decoder_stage_0.mlmodelc"), cpu: true)
    try await report(standard.appending(path: "decoder-stage1.mlmodelc"), function: "f64")
    try await report(standard.appending(path: "decoder_stage_2_2d_fixed_w768.mlmodelc"))
    try await report(standard.appending(path: "decoder_stage_3_2d_fixed_w1536.mlmodelc"))
}
let fast = root.appending(path: "fast/ANE128.mlmodelc")
if FileManager.default.fileExists(atPath: fast.path) { try await report(fast) }
