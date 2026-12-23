import Foundation
import IrodoriCommand

func start(_ args: [String]) async throws {
    configureCommandPrecision()
    let output = try reserveJSONOutput()
    defer { try? output.close() }
    if args.first == "--connect", args.count == 2 {
        try await proxy(args[1], output: output.fileDescriptor)
        return
    }
    let options = try Options(args, extra: ["listen", "idle-seconds", "queue-limit"])
    let listener = try options.flags["listen"].map(LocalSocket.Listener.init)
    let service = InferenceService(options, connection: listener == nil ? "stdio" : "unix")
    if listener == nil { try await service.prepareStdio() }
    else { try await service.startJobs() }
    do {
        if let listener {
            await listen(listener, service: service)
        } else {
            try await serveStdio(service, output: output.fileDescriptor)
        }
    } catch {
        await service.shutdown()
        throw error
    }
    await service.shutdown()
}

let args = Array(CommandLine.arguments.dropFirst())
if args == ["--help"] {
    print("""
    irodori-mcp [options]                  Start a dedicated stdio MCP server
    irodori-mcp --listen SOCKET [options]  Run a foreground, same-user shared service
    irodori-mcp --connect SOCKET           Forward stdio to that service
    \(Options.help)
    \(Options.serviceHelp)
    """)
} else {
    do { try await start(args) }
    catch {
        FileHandle.standardError.write(Data("irodori-mcp: \(error.localizedDescription)\n".utf8))
        exit(1)
    }
}
