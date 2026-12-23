import Foundation
import IrodoriCommand
import IrodoriKit
import MCP

struct Batch: Decodable, Sendable {
    let items: [SpeechRequest]
    let mode: BatchMode?
}

struct Empty: Decodable, Sendable {}

struct Inventory: Encodable, Sendable {
    let adapters: [String]
    let references: [String]
    let decoder: String
    let sampleRate: Int
    let mode: String
    let maxBatch: Int
}

actor Service {
    let options: Options
    private var engine: IrodoriEngine?
    private var busy = false
    static let limit = 32

    init(options: Options) { self.options = options }

    func run(_ items: [SpeechRequest], mode: BatchMode? = nil) async throws -> BatchResult {
        guard (1...Self.limit).contains(items.count) else { throw Usage("Expected 1 to 32 items") }
        guard !busy else { throw Usage("A synthesis request is already running. Retry after it completes.") }
        busy = true
        defer { busy = false }
        let loaded: IrodoriEngine
        if let engine {
            loaded = engine
        } else {
            loaded = try await IrodoriEngine(options.engine)
            engine = loaded
        }
        try Task.checkCancellation()
        return try await render(items, engine: loaded, output: options.output, mode: mode ?? options.mode)
    }
}

func start(_ options: Options) async throws {
    configureCommandPrecision()
    let output = try reserveJSONOutput()
    defer { try? output.close() }
    let service = Service(options: options)
    let server = Server(name: "irodori", version: "0.1.0")
    let inventory = Inventory(adapters: options.engine.adapters.keys.sorted(),
                              references: options.engine.references.keys.sorted(),
                              decoder: options.engine.decoder.rawValue,
                              sampleRate: options.engine.decoder.sampleRate,
                              mode: options.mode.rawValue, maxBatch: Service.limit)
    let line: Value = [
        "type": "object",
        "properties": [
            "text": ["type": "string", "minLength": 1, "description": "Japanese transcript including optional delivery tags."],
            "id": ["type": "string", "description": "Optional caller label, never a filename."],
            "voice": ["type": "string", "description": "Voice description. Omit when using a reference."],
            "style": ["type": "string", "description": "Speaking style."],
            "adapter": ["type": "string", "description": "LoRA alias from irodori_info. Omit for base."],
            "reference": ["type": "string", "description": "Registered reference alias. Use only with permission."],
            "seed": ["type": "integer", "description": "Default 0."],
            "seconds": ["type": "number", "minimum": 0.5, "maximum": 60,
                        "description": "Omit to predict duration."],
        ],
        "required": ["text"],
        "additionalProperties": false,
        "not": ["required": ["voice", "reference"]],
    ]
    await server.addTool(
        Tool(name: "irodori_info", description: "List configured voice aliases, decoder and batch settings.",
             inputSchema: ["type": "object", "additionalProperties": false], annotations: [.readOnly]),
        arguments: Empty.self, output: Inventory.self
    ) { _, _ in inventory }
    await server.addTool(
        Tool(name: "irodori_speak", description: "Synthesize Japanese speech. Creates a local WAV and returns its path and timings.",
             inputSchema: line),
        arguments: SpeechRequest.self, output: BatchResult.self
    ) { item, _ in try await service.run([item]) }
    await server.addTool(
        Tool(name: "irodori_batch", description: "Generate up to 32 local WAVs. Returns paths in request order.",
             inputSchema: [
                "type": "object", "properties": [
                    "items": ["type": "array", "items": line, "minItems": 1, "maxItems": .int(Service.limit)],
                    "mode": ["type": "string", "enum": ["auto", "serial", "pipeline"],
                             "description": "Override the server schedule for this batch only. Auto pipelines two or more standard-decoder items."],
                ],
                "required": ["items"], "additionalProperties": false,
             ]),
        arguments: Batch.self, output: BatchResult.self
    ) { batch, _ in try await service.run(batch.items, mode: batch.mode) }
    let transport = StdioTransport(output: .init(rawValue: output.fileDescriptor))
    try await server.start(transport: transport)
    try await server.waitUntilFinished()
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--help"] {
    print("irodori-mcp [options]\n" + Options.help)
} else {
    do {
        try await start(Options(args))
    } catch {
        FileHandle.standardError.write(Data("irodori-mcp: \(error.localizedDescription)\n".utf8))
        exit(1)
    }
}
