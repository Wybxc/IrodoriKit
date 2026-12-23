import Foundation
import IrodoriKit
import IrodoriCommand

let usage = """
irodori speak --text TEXT [--voice DESCRIPTION | --ref NAME] [--style STYLE] [--lora NAME] [--seed N] [--seconds S]
irodori batch --input FILE  (JSON array, or - for stdin)
\(Options.help)
"""

func run(_ args: [String]) async throws {
    configureCommandPrecision()
    guard let command = args.first, ["speak", "batch"].contains(command) else { throw Usage(usage) }
    let options = try Options(Array(args.dropFirst()), extra: command == "speak"
                              ? ["text", "voice", "ref", "style", "lora", "seed", "seconds"] : ["input"])
    let flags = options.flags
    let requests: [SpeechRequest]
    if command == "speak" {
        guard let text = flags["text"] else { throw Usage("Missing --text") }
        let seed = try flags["seed"].map { value in
            guard let n = Int(value) else { throw Usage("Invalid --seed") }
            return n
        }
        let seconds = try flags["seconds"].map { value in
            guard let n = Float(value) else { throw Usage("Invalid --seconds") }
            return n
        }
        requests = [.init(text: text, voice: flags["voice"], style: flags["style"],
                          adapter: flags["lora"], reference: flags["ref"], seed: seed, seconds: seconds)]
    } else {
        guard let file = flags["input"] else { throw Usage("Missing --input") }
        let data = file == "-" ? FileHandle.standardInput.readDataToEndOfFile() : try Data(contentsOf: URL(fileURLWithPath: file))
        requests = try JSONDecoder().decode([SpeechRequest].self, from: data)
    }
    let output = try reserveJSONOutput()
    let engine = try await IrodoriEngine(options.engine)
    let result = try await render(requests, engine: engine, output: options.output, mode: options.mode)
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    var data = try encoder.encode(result)
    data.append(10)
    try output.write(contentsOf: data)
}

if CommandLine.arguments.count == 1 || CommandLine.arguments.contains("--help") {
    print(usage)
} else {
    do { try await run(Array(CommandLine.arguments.dropFirst())) }
    catch {
        FileHandle.standardError.write(Data("irodori: \(error.localizedDescription)\n".utf8))
        exit(1)
    }
}
