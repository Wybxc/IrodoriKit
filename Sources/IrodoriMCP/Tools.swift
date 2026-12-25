import Foundation
import IrodoriCommand
import IrodoriJobs
import IrodoriKit
import MCP

private struct ModelQuery: Decodable, Sendable { let model_id: String? }

// A client can skip JSON Schema validation. Never silently fall back to the
// default model when an agent passed a path to the wrong tool.
private struct ByID<Input: Decodable & Sendable>: Decodable, Sendable {
    private enum Key: String, CodingKey { case path, modelPath = "model_path" }
    let value: Input

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Key.self)
        guard !fields.contains(.path), !fields.contains(.modelPath) else {
            throw Usage("Pass path to irodori_register_model first, then use the returned model_id here.")
        }
        value = try Input(from: decoder)
    }
}

/// A single audition has the same flat fields as a line, plus its target.
private struct Audition: Decodable, Sendable {
    let line: Line
    let modelID: String?

    init(from decoder: Decoder) throws {
        line = try Line(fieldsFrom: decoder)
        modelID = try ModelQuery(from: decoder).model_id
    }
}

private enum Schema {
    static let modelID: Value = [
        "type": "string", "minLength": 1,
        "description": "Target from irodori_info or irodori_register_model. Synthesis uses the configured default if omitted. Omit on retry_of.",
    ]
    static let query: Value = [
        "type": "object", "properties": ["model_id": modelID], "additionalProperties": false,
    ]
    static let register: Value = [
        "type": "object", "properties": [
            "path": ["type": "string", "pattern": "^/",
                     "description": "Absolute path on the server to a trusted checkpoint directory or .safetensors file."],
            "revision": ["type": "string", "minLength": 1,
                         "description": "Local revision label, default local. Use a new label when replacing weights."],
            "label": ["type": "string", "minLength": 1,
                      "description": "Optional display name shared by clients. May repeat. Use model_id for selection."],
        ],
        "required": ["path"], "additionalProperties": false,
    ]
    static let mode: Value = [
        "type": "string", "enum": ["auto", "serial", "pipeline"],
        "description": "Override scheduling for this call. Auto pipelines 2+ standard items.",
    ]
    static func line(single: Bool = false) -> Value {
        var fields: [String: Value] = [
            "text": ["type": "string", "minLength": 1, "description": "Japanese transcript to keep with the take."],
            "reading": ["type": "string", "description": "Optional spoken form, including delivery tags."],
            "id": ["type": "string", "description": "Legacy caller label, never a path."],
            "line_id": ["type": "string", "description": "Stable script position. Defaults to id or the input index."],
            "take_id": ["type": "string", "description": "Candidate at this line. Defaults to A."],
            "speaker": ["type": "string", "description": "Named defaults from irodori_info. Item settings take precedence."],
            "caption": ["type": "string", "description": "v4 only. One description of voice and delivery, optionally with reference audio."],
            "clear_voice": ["type": "boolean", "description": "Ignore the preset identity. Omit voice, reference, references and embedding. Other preset defaults still apply."],
            "voice": ["type": "string", "description": "v5 voice description, mutually exclusive with reference. Use only if assets.profile.capabilities.voice is true."],
            "style": ["type": "string", "description": "v5 speaking style. For v4 use caption."],
            "adapter": ["type": "string", "description": "Registered LoRA alias."],
            "split": ["type": "string", "enum": ["auto", "single"],
                      "description": "Auto splits long transcripts into one WAV per take. Explicit seconds and continuation use one pass."],
            "continuation": [
                "type": "object", "required": ["audio", "original_text"], "additionalProperties": false,
                "description": "v5 only. Continue a registered recording. Put only new speech in text. Returns only the new audio.",
                "properties": [
                    "audio": ["type": "string", "description": "Alias from service.references."],
                    "original_text": ["type": "string", "minLength": 1, "description": "Accurate transcript with punctuation and tags."],
                ],
            ],
            "embedding": ["type": "string", "description": "Speaker Inversion alias from service.embeddings. Replaces voice and reference audio."],
            "references": ["type": "array", "minItems": 1, "items": ["type": "string"],
                           "description": "Ordered aliases from service.references for one authorized voice. Use instead of reference, embedding or voice. Combined cap in max_reference_seconds."],
            "reference": ["type": "string", "description": "Registered reference alias. Use only with permission."],
            "seed": ["type": "integer", "description": "Default 0."],
            "seconds": ["type": "number", "minimum": 0.5, "maximum": 60,
                        "description": "Omit for predicted duration unless supplied by speaker."],
        ]
        if single { fields["model_id"] = modelID }
        return ["type": "object", "properties": .object(fields),
                "required": ["text"], "additionalProperties": false]
    }
    static let batch: Value = [
        "type": "object", "properties": [
            "model_id": modelID,
            "items": ["type": "array", "items": line(), "minItems": 1, "maxItems": .int(Inventory.shortLimit)],
            "mode": mode,
        ],
        "required": ["items"], "additionalProperties": false,
    ]
    static let submit: Value = [
        "type": "object", "properties": [
            "model_id": modelID,
            "items": ["type": "array", "items": line(), "minItems": 1, "maxItems": .int(Plans.maxItems)],
            "plan": ["type": "string", "description": "Relative .json or .jsonl name under the registered plans directory."],
            "request_id": ["type": "string", "description": "Replay unchanged input to recover a receipt even if assets are offline. Use a new key for new work."],
            "parent_job_id": ["type": "string", "description": "Previous job for a new selection of pickup takes."],
            "retry_of": ["type": "string", "description": "Repeat failures marked retryable with their original settings."],
            "mode": mode,
            "order": ["type": "string", "enum": ["input", "adapter"],
                      "description": "Default input. Group by adapter for offline work. Manifest always uses input order."],
            "analyze": ["type": "boolean", "description": "Include quiet ranges and approximate text rate in metrics."],
        ],
        "additionalProperties": false,
    ]
    static let status: Value = [
        "type": "object", "properties": [
            "job_id": ["type": "string"],
            "after": ["type": "integer", "minimum": 0, "description": "Use next_cursor from the last page. Default 0."],
            "limit": ["type": "integer", "minimum": 1, "maximum": 128, "description": "Default 32."],
            "wait_ms": ["type": "integer", "minimum": 0, "maximum": 30000,
                        "description": "Wait for a new event or job completion. Default 0."],
        ],
        "required": ["job_id"], "additionalProperties": false,
    ]
    static let cancel: Value = [
        "type": "object", "properties": ["job_id": ["type": "string"]],
        "required": ["job_id"], "additionalProperties": false,
    ]
}

private func progress(_ context: Server.HandlerContext) -> ProgressSink? {
    guard context.meta?.progressToken != nil else { return nil }
    return { count, total in try? await context.reportProgress(Double(count), total: Double(total)) }
}

private func receipt(_ value: JobStatus, task: Bool = false) throws -> CallTool.Result {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.withoutEscapingSlashes]
    let text = String(decoding: try encoder.encode(value), as: UTF8.self)
    return try .structured(value, content: [.text(text)], isError: task && value.state == .failed)
}

/// The persistent job owns its work. A negotiated MCP task observes it until
/// completion. Only explicit task cancellation asks the service to stop it.
private func submit(_ request: Submission, service: InferenceService, task: TaskContext,
                    manager: TaskManager) async throws -> CallTool.Result {
    try Task.checkCancellation()
    var value = try await service.submit(request)
    guard let taskID = task.taskID else { return try receipt(value) }
    let id = value.jobID
    await task.setStatusMessage("job_id=\(id)")
    do {
        var cursor = 0
        while !value.state.finished {
            value = try await service.status(.init(id, after: cursor, limit: 128, wait: 5000))
            if value.nextCursor > cursor {
                cursor = value.nextCursor
                let message = "job_id=\(id) \(cursor)/\(value.total)"
                await task.setStatusMessage(message)
                try? await task.reportProgress(Double(cursor), total: Double(value.total), message: message)
            }
            try Task.checkCancellation()
        }
        value.events = []
        value.nextCursor = 0
        value.hasMore = value.ready + value.failed + value.cancelled > 0
        return try receipt(value, task: true)
    } catch is CancellationError {
        if try await manager.record(id: taskID)?.status == .cancelled {
            _ = try? await service.cancel(id)
        }
        throw CancellationError()
    }
}

func makeServer(_ service: InferenceService, connection: String) async -> Server {
    let guidance = """
        Use plain text for neutral speech. For expressive delivery or wordless reactions, check the target's \
        delivery in irodori_info with model_id or the irodori_register_model result. Read delivery.guide_url once per model revision when \
        available, or use delivery.guide offline. Guide: \(DeliveryGuide.documentation)
        """
    let server = Server(name: "irodori", version: IrodoriRuntime.version, instructions: """
        Use irodori_info for models and service state. For an unlisted checkpoint use irodori_register_model \
        with its absolute path, even while busy. Pass the returned model_id to synthesis. Models load \
        automatically and the default stays fixed. \(guidance)
        For one clip use irodori_speak, \
        for up to 32 synchronous clips use irodori_batch. For a recording round use irodori_submit \
        with stable line_id and take_id values. Save job_id. Replay the same request_id only with \
        unchanged input. Poll irodori_status from after=0, then use next_cursor until the job is \
        finished and has_more is false. Use directory and file from ready events to locate local WAVs. \
        Use retry_of only for retryable failures. For a creative change use parent_job_id, a new request_id \
        and a new take_id.
        """)
    let manager = TaskManager()
    await server.serveTasks(with: manager)
    await server.addTool(
        Tool(name: "irodori_info", description: "With no arguments list models, default_model_id and service (voices, engine and queue). Pass model_id for assets.profile (family, generator, sampling_steps, capabilities) and delivery guide. Check capabilities.caption, voice, style, reference, embedding, continuation, long_text and exclusive_inputs before synthesis. \(guidance)",
             inputSchema: Schema.query, annotations: [.readOnly]),
        arguments: ByID<ModelQuery>.self, output: Inventory.self
    ) { request, _ in
        if let id = request.value.model_id {
            return try await .model(service.info(modelID: id))
        }
        return await .overview(service.info(), connection: connection)
    }
    await server.addTool(
        Tool(name: "irodori_register_model",
             description: "Register a trusted path with optional revision and display label without loading weights, even when busy. Reuse its model_id for synthesis or queue a job with irodori_submit. \(guidance)",
             inputSchema: Schema.register),
        arguments: RegisterModel.self, output: Inventory.self
    ) { request, _ in
        try await .model(request.register(on: service))
    }
    await server.addTool(
        Tool(name: "irodori_speak", description: "Synthesize a Japanese audition. Return a local WAV path and timing. \(guidance)",
             inputSchema: Schema.line(single: true)),
        arguments: ByID<Audition>.self, output: BatchResult.self
    ) { request, context in
        try await service.run([request.value.line], modelID: request.value.modelID, progress: progress(context))
    }
    await server.addTool(
        Tool(name: "irodori_batch", description: "Generate 1–32 WAVs in input order with one top-level model_id. For durable work use irodori_submit. \(guidance)",
             inputSchema: Schema.batch),
        arguments: ByID<ShortBatch>.self, output: BatchResult.self
    ) { request, context in
        let batch = request.value
        guard (1...Inventory.shortLimit).contains(batch.items.count) else {
            throw Usage("Expected 1...32 items. Use irodori_submit for longer plans.")
        }
        return try await service.run(batch.items, mode: batch.mode, modelID: batch.modelID, progress: progress(context))
    }
    await server.addTool(
        Tool(name: "irodori_submit",
             description: "Queue a round with one top-level model_id. Provide exactly one of items, plan or retry_of. Retry reuses the original model. Save job_id for status or cancellation. \(guidance)",
             inputSchema: Schema.submit, execution: .taskOptional),
        arguments: ByID<Submission>.self
    ) { request, context in
        try await context.runAsTask(pollInterval: .milliseconds(500)) { task in
            try await submit(request.value, service: service, task: task, manager: manager)
        }
    }
    await server.addTool(
        Tool(name: "irodori_status",
             description: "Read new completions by cursor. Consume directory/file only on ready. Continue while has_more or work is running.",
             inputSchema: Schema.status, annotations: [.readOnly]),
        arguments: StatusQuery.self, output: JobStatus.self
    ) { query, _ in try await service.status(query) }
    await server.addTool(
        Tool(name: "irodori_cancel", description: "Cancel outstanding items in a job. Retain all committed WAVs and their metadata.",
             inputSchema: Schema.cancel),
        arguments: JobID.self, output: JobStatus.self
    ) { request, _ in try await service.cancel(request.job_id) }
    return server
}
