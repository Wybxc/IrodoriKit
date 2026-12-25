import Foundation
import IrodoriCommand
import IrodoriJobs
import IrodoriKit

let usage = """
irodori info [--model-id ID]                List models and service state, or inspect one ID
irodori register-model --connect SOCKET --path PATH [--revision REV] [--label NAME]
irodori doctor                              Check local setup without loading weights
irodori prepare decoder --input DIR [--type standard|fast] [--output DIR]
irodori prepare encoder --input DIR [--output DIR]
irodori speak (--text TEXT | --text-file FILE) [--split auto|single] [--reading TEXT] [--speaker KEY] [--line-id ID] [--take-id ID]
              [--ref NAME ... | --ref-wav FILE ... | --ref-embed FILE | --speaker-embedding NAME] [--caption DESCRIPTION] [--voice DESCRIPTION] [--style STYLE] [--lora NAME] [--seed N] [--seconds S]
              [--out FILE.wav] [--play]
irodori batch --input FILE                  JSON array or JSONL, - for stdin
irodori run (--input FILE | --plan NAME | --retry-of JOB) [job options]
irodori submit --connect SOCKET (same inputs as run)
irodori status --job-id JOB [--after N] [--limit N] [--wait-ms N]
irodori wait --connect SOCKET --job-id JOB [--after N]
irodori resume --job-id JOB [--after N]     Resume locally using the original options
irodori cancel --connect SOCKET --job-id JOB
irodori picks --input FILE --output DIR     Resolve a picks.json array to chosen WAVs

--text-file FILE       Read UTF-8 text (- for stdin). Auto splits overflow into one WAV with 300 ms gaps.
--split single         Keep a single pass. Explicit seconds or continuation always use one pass.
--clear-voice          Ignore the preset voice source while retaining delivery, adapter and timing.
--ref NAME / --ref-wav FILE  Repeat in order for one speaker (48 kHz, up to 120 s combined).
--continuation-wav FILE | --continuation NAME  v5 previous audio, requires --original-text TEXT.
                       Supply only the new speech in --text. Output excludes the previous audio.
--ref-embed FILE       Speaker Inversion instead of recordings or --voice. No encoder required.
--caption DESCRIPTION  v4 voice and delivery, optionally with --ref. For v5 use --voice or --style.
--connect SOCKET       Share the service of irodori-mcp --listen SOCKET
--model-id ID          Select a model for this call without changing the service default
--play                 Play the WAV locally after synthesis (speak only)
--out FILE.wav         Export a named WAV without overwriting an existing file (speak only)
--request-id KEY       Idempotent submission. Use a new key for new input
--parent-job-id JOB    Record the parent of a pickup round
--order input|adapter  Keep input order or group by adapter
--analyze true|false   Include quiet ranges and text rate in clip metadata
--format jsonl|json    Stream job events (default) or print only the final summary
\(Options.help)
"""

private enum Command: String {
    case registerModel = "register-model", info, doctor, speak, batch, run, submit, status, wait, resume, cancel, picks

    var flags: Set<String> {
        switch self {
        case .info: ["connect", "model-id"]
        case .registerModel: ["connect", "path", "revision", "label"]
        case .doctor: ["model-id"]
        case .speak: ["connect", "model-id", "text", "text-file", "split", "reading", "id", "speaker", "line-id", "take-id",
                      "caption", "voice", "clear-voice", "ref", "ref-wav", "ref-embed", "speaker-embedding", "continuation-wav", "continuation", "original-text", "style", "lora", "seed", "seconds", "out", "play"]
        case .batch: ["connect", "input", "model-id"]
        case .run, .submit: ["connect", "model-id", "input", "plan", "request-id", "parent-job-id",
                            "retry-of", "order", "analyze", "format"]
        case .status: ["connect", "job-id", "after", "limit", "wait-ms"]
        case .wait: ["connect", "job-id", "after", "format"]
        case .resume: ["job-id", "after", "format"]
        case .cancel: ["connect", "job-id"]
        case .picks: ["input"]
        }
    }
}

private struct Record: Encodable {
    let type: String
    let job_id: String
    var event: JobEvent?
    var job: JobStatus?
}

private struct Invocation {
    let command: Command
    let options: Options
    let output: FileHandle
    var flags: [String: String] { options.flags }
    var mode: BatchMode? { flags["mode"] == nil ? nil : options.mode }
    var stream: Bool { flags["format"] != "json" }

    init(_ args: [String]) throws {
        guard let name = args.first, let action = Command(rawValue: name) else { throw Usage(usage) }
        command = action
        options = try Options(Array(args.dropFirst()), extra: action.flags,
                              inspectInstallation: action == .doctor)
        output = try reserveJSONOutput()
        if flags["connect"] != nil {
            let local = Set(options.flags.keys).subtracting(action.flags).subtracting(["mode"])
            guard local.isEmpty && !options.hasRegistrations else {
                throw Usage("Configure models, aliases, plans and output on the server when using --connect")
            }
        } else if [.registerModel, .submit, .wait, .cancel].contains(action) {
            throw Usage("\(action.rawValue) requires --connect SOCKET. Use run or resume for local rendering.")
        }
        guard ["jsonl", "json"].contains(flags["format"] ?? "jsonl") else {
            throw Usage("Use --format jsonl or json")
        }
    }

    func write(_ object: some Encodable, pretty: Bool = false) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        if pretty { encoder.outputFormatting.insert(.prettyPrinted) }
        var data = try encoder.encode(object)
        data.append(10)
        try output.write(contentsOf: data)
    }

    func required(_ name: String) throws -> String {
        guard let value = flags[name] else { throw Usage("Missing --\(name)") }
        return value
    }

    func number<T: LosslessStringConvertible>(_ flag: String) throws -> T? {
        guard let raw = flags[flag] else { return nil }
        guard let value = T(raw) else { throw Usage("Invalid --\(flag)") }
        return value
    }

    func input(_ path: String) throws -> Data {
        path == "-" ? FileHandle.standardInput.readDataToEndOfFile()
                    : try Data(contentsOf: URL(fileURLWithPath: path))
    }

    func read(_ path: String) throws -> [Line] {
        try Plans.decode(input(path))
    }

    func short() throws -> ShortBatch {
        if command == .batch {
            return try ShortBatch(items: read(required("input")), mode: mode, modelID: flags["model-id"])
        }
        let text: String
        if let path = flags["text-file"] {
            guard flags["text"] == nil, let contents = String(data: try input(path), encoding: .utf8) else {
                throw Usage("Use one UTF-8 --text-file or --text")
            }
            text = contents
        } else { text = try required("text") }
        var line = Line(text: text)
        if let raw = flags["split"] {
            guard let split = TextSplit(rawValue: raw) else { throw Usage("Use --split auto or single") }
            line.split = split
        }
        line.id = flags["id"]
        line.lineID = flags["line-id"]
        line.takeID = flags["take-id"]
        line.speaker = flags["speaker"]
        line.reading = flags["reading"]
        line.caption = flags["caption"]
        line.clearVoice = flags["clear-voice"] == nil ? nil : true
        line.voice = flags["voice"]
        line.style = flags["style"]
        line.adapter = flags["lora"]
        if !options.recordingNames.isEmpty { line.references = options.recordingNames }
        line.embedding = flags["speaker-embedding"]
        if flags["continuation"] != nil || flags["original-text"] != nil {
            line.continuation = try AudioContinuation(audio: required("continuation"), originalText: required("original-text"))
        }
        line.seed = try number("seed")
        line.seconds = try number("seconds")
        return ShortBatch(items: [line], mode: mode, modelID: flags["model-id"])
    }

    func submission() throws -> Submission {
        var request = Submission()
        request.items = try flags["input"].map(read)
        request.modelID = flags["model-id"]
        request.plan = flags["plan"]
        request.requestID = flags["request-id"]
        request.parentJobID = flags["parent-job-id"]
        request.retryOf = flags["retry-of"]
        request.mode = mode
        request.order = try flags["order"].map {
            guard let value = JobOrder(rawValue: $0) else { throw Usage("Use --order input or adapter") }
            return value
        }
        request.analyze = try number("analyze")
        return request
    }

    func follow(_ id: String, on endpoint: Endpoint) async throws -> Int32 {
        var cursor: Int = try number("after") ?? 0
        while true {
            var page = try await endpoint.status(.init(id, after: cursor, limit: 128, wait: 15000))
            if stream {
                for event in page.events {
                    try write(Record(type: "event", job_id: id, event: event))
                }
            }
            cursor = page.nextCursor
            if page.state.finished && !page.hasMore {
                page.events = []
                if stream { try write(Record(type: "summary", job_id: id, job: page)) }
                else { try write(page) }
                return page.state == .completed ? 0 : 2
            }
        }
    }

    func execute(_ endpoint: Endpoint) async throws -> Int32 {
        switch command {
        case .info:
            try await write(endpoint.info(options))
        case .registerModel:
            let path = URL(fileURLWithPath: try required("path")).standardizedFileURL.path
            let request = RegisterModel(path: path, revision: flags["revision"], label: flags["label"])
            try await write(endpoint.registerModel(request))
        case .doctor:
            let target = try options.selected
            let report = target.engine.inspect()
            try output.write(contentsOf: Data(setupSummary(target, report).utf8))
            return report.missing.isEmpty && report.issue == nil ? 0 : 1
        case .speak, .batch:
            let target = try flags["out"].map(wavDestination)
            var result = try await endpoint.run(short(), single: command == .speak)
            guard let first = result.files.first else { throw Usage("The service returned no WAV files") }
            if let target {
                let source = URL(fileURLWithPath: first.path)
                try FileManager.default.createDirectory(at: target.deletingLastPathComponent(),
                                                        withIntermediateDirectories: true)
                try FileManager.default.copyItem(at: source, to: target)
                result.files[0].path = target.path
            }
            try write(result, pretty: true)
            if flags["play"] != nil { try playWAV(result.files[0].path) }
        case .run, .submit:
            let receipt = try await endpoint.submit(submission())
            if command == .submit { try write(receipt); return 0 }
            if stream { try write(Record(type: "submitted", job_id: receipt.jobID, job: receipt)) }
            return try await follow(receipt.jobID, on: endpoint)
        case .wait, .resume:
            return try await follow(required("job-id"), on: endpoint)
        case .cancel:
            try await write(endpoint.cancel(required("job-id")))
        case .picks:
            let picks = try JSONDecoder().decode([Pick].self, from: input(required("input")))
            try write(resolvePicks(picks, output: options.output))
        case .status:
            let query = try StatusQuery(required("job-id"), after: number("after"), limit: number("limit"),
                                        wait: number("wait-ms"))
            if flags["connect"] == nil {
                guard query.waitMilliseconds == nil else { throw Usage("Use --connect for long polling") }
                try write(InferenceService.offlineStatus(query, output: options.output))
            } else { try await write(endpoint.status(query)) }
        }
        return 0
    }

    func run() async throws -> Int32 {
        let endpoint = try await Endpoint.open(options)
        do {
            let code = try await execute(endpoint)
            await endpoint.close()
            return code
        } catch {
            await endpoint.close()
            throw error
        }
    }
}

if CommandLine.arguments.dropFirst().elementsEqual(["--version"]) {
    print(IrodoriRuntime.version)
} else if CommandLine.arguments.count == 1 || CommandLine.arguments.contains("--help") {
    print(usage)
} else {
    configureCommandPrecision()
    do {
        if CommandLine.arguments[1] == "prepare" {
            try prepareAssets(Array(CommandLine.arguments.dropFirst(2)))
            exit(0)
        }
        let invocation = try Invocation(Array(CommandLine.arguments.dropFirst()))
        let status = try await invocation.run()
        if status != 0 { exit(status) }
    } catch {
        FileHandle.standardError.write(Data("irodori: \(error.localizedDescription)\n".utf8))
        exit(1)
    }
}
