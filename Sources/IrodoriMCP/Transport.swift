import Darwin
import Dispatch
import Foundation
import IrodoriCommand
import IrodoriJobs
import MCP

func serveStdio(_ service: InferenceService, output: Int32) async throws {
    let server = await makeServer(service, connection: "stdio")
    let transport = StdioTransport(output: .init(rawValue: output))
    try await server.start(transport: transport)
    try await server.waitUntilFinished()
}

private func forward(_ source: StdioTransport, to destination: StdioTransport) async throws {
    for try await frame in await source.receive() {
        try await destination.send(frame)
    }
}

/// Keep the MCP client's ordinary stdio configuration. Forward JSON-RPC frames
/// in both directions including initialization, cancellation and notifications.
func proxy(_ path: String, output: Int32) async throws {
    let fd = try LocalSocket.connect(path)
    defer { close(fd) }
    let stdio = StdioTransport(output: .init(rawValue: output))
    let remote = StdioTransport(input: .init(rawValue: fd), output: .init(rawValue: fd))
    try await stdio.connect()
    try await remote.connect()
    try await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask { try await forward(stdio, to: remote) }
        group.addTask { try await forward(remote, to: stdio) }
        let outcome = await group.nextResult()
        group.cancelAll()
        await stdio.disconnect()
        await remote.disconnect()
        try outcome?.get()
    }
}

private enum SessionEvent: Sendable {
    case open(Int32), finished(Int32)
}

/// Each stream has its own protocol handshake and request IDs. Only the
/// engine, job store and queue are shared.
func listen(_ listener: LocalSocket.Listener, service: InferenceService) async {
    let fd = listener.fd
    let (events, feed) = AsyncStream.makeStream(of: SessionEvent.self)
    let queue = DispatchQueue(label: "irodori.accept")
    let source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
    source.setEventHandler {
        while true {
            let peer = Darwin.accept(fd, nil, nil)
            if peer < 0 {
                if errno == EINTR { continue }
                break
            }
            guard LocalSocket.sameUser(peer) else { close(peer); continue }
            _ = fcntl(peer, F_SETFD, FD_CLOEXEC)
            if case .terminated = feed.yield(.open(peer)) { close(peer) }
        }
    }
    let signals = [SIGINT, SIGTERM].map { number in
        signal(number, SIG_IGN)
        let handler = DispatchSource.makeSignalSource(signal: number, queue: queue)
        handler.setEventHandler { feed.finish() }
        handler.resume()
        return handler
    }
    source.resume()
    var clients = [Int32: Task<Void, Never>]()
    for await event in events {
        switch event {
        case .open(let peer):
            guard clients.count < 32 else { close(peer); continue }
            clients[peer] = Task {
                let server = await makeServer(service, connection: "unix")
                let transport = StdioTransport(input: .init(rawValue: peer), output: .init(rawValue: peer))
                do {
                    try await server.start(transport: transport)
                    try await server.waitUntilFinished()
                } catch {
                    await server.stop()
                }
                await transport.disconnect()
                feed.yield(.finished(peer))
            }
        case .finished(let peer):
            clients.removeValue(forKey: peer)
            close(peer)
        }
    }
    for handler in signals { handler.cancel() }
    source.cancel()
    queue.sync {}
    for client in clients.keys { Darwin.shutdown(client, SHUT_RDWR) }
    for (client, session) in clients {
        await session.value
        close(client)
    }
    withExtendedLifetime(listener) {}
}
