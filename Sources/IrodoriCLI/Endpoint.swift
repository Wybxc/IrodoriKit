import Darwin
import Foundation
import IrodoriCommand
import IrodoriJobs
import IrodoriKit
import MCP

/// The connected CLI uses the same MCP contract as a remote stdio client.
/// Local commands call the service directly and do not start another process.
enum Endpoint: Sendable {
    case local(InferenceService)
    case shared(Client, Int32)

    static func open(_ options: Options) async throws -> Endpoint {
        guard let path = options.flags["connect"] else {
            return .local(InferenceService(models: options.models, recovery: .requestedOnly))
        }
        let fd = try LocalSocket.connect(path)
        let client = Client(name: "irodori-cli", version: IrodoriRuntime.version)
        let transport = StdioTransport(input: .init(rawValue: fd), output: .init(rawValue: fd))
        do {
            _ = try await client.connect(transport: transport)
            // Older servers silently ignored unknown fields on synthesis tools.
            if options.flags["model-id"] != nil,
               try await !client.listTools().tools.contains(where: { $0.name == "irodori_register_model" }) {
                throw Usage("This server lacks model registration. Upgrade irodori-mcp before using --model-id.")
            }
            return .shared(client, fd)
        } catch {
            await transport.disconnect()
            Darwin.close(fd)
            throw error
        }
    }

    func close() async {
        switch self {
        case .local(let service): await service.shutdown()
        case .shared(let client, let fd):
            await client.disconnect()
            Darwin.close(fd)
        }
    }

    private func invoke(_ client: Client, _ name: String, _ args: some Encodable) async throws -> Value {
        let result = try await client.callTool(name: name, arguments: try Value(encoding: args).objectValue)
        guard !result.isError, let content = result.structuredContent else {
            throw Usage(result.content.compactMap(\.textValue).first ?? "The server returned no structured result")
        }
        return content
    }

    private func call<T: Decodable>(_ client: Client, _ name: String, _ args: some Encodable) async throws -> T {
        let content = try await invoke(client, name, args)
        return try JSONDecoder().decode(T.self, from: JSONEncoder().encode(content))
    }

    func info(_ options: Options) async throws -> Value {
        let id = options.flags["model-id"]
        switch self {
        case .local(let service):
            let inventory: Inventory
            if let id { inventory = try await .model(service.info(modelID: id), local: options.selected) }
            else { inventory = await .overview(service.info(), connection: "cli") }
            return try Value(encoding: inventory)
        case .shared(let client, _):
            return try await invoke(client, "irodori_info", id.map { ["model_id": $0] } ?? [:])
        }
    }

    func registerModel(_ request: RegisterModel) async throws -> Value {
        guard case .shared(let client, _) = self else { throw Usage("register-model requires --connect SOCKET") }
        if request.label != nil {
            let tools = try await client.listTools().tools
            let tool = tools.first { $0.name == "irodori_register_model" }
            guard tool?.inputSchema.objectValue?["properties"]?.objectValue?["label"] != nil else {
                throw Usage("Upgrade irodori-mcp before using --label. This server would ignore it.")
            }
        }
        return try await invoke(client, "irodori_register_model", request)
    }

    func run(_ batch: ShortBatch, single: Bool) async throws -> BatchResult {
        switch self {
        case .local(let service): return try await service.run(batch.items, mode: batch.mode, modelID: batch.modelID)
        case .shared(let client, _):
            if single, batch.mode == nil, batch.modelID == nil, let line = batch.items.first {
                return try await call(client, "irodori_speak", line)
            }
            return try await call(client, "irodori_batch", batch)
        }
    }

    func submit(_ request: Submission) async throws -> JobStatus {
        switch self {
        case .local(let service): return try await service.submit(request)
        case .shared(let client, _): return try await call(client, "irodori_submit", request)
        }
    }

    func status(_ query: StatusQuery) async throws -> JobStatus {
        switch self {
        case .local(let service): return try await service.status(query)
        case .shared(let client, _): return try await call(client, "irodori_status", query)
        }
    }

    func cancel(_ id: String) async throws -> JobStatus {
        switch self {
        case .local(let service): return try await service.cancel(id)
        case .shared(let client, _): return try await call(client, "irodori_cancel", JobID(id))
        }
    }
}
