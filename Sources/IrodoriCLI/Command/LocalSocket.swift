import Darwin
import Foundation

/// Local MCP transport. Both endpoints authenticate the effective uid using
/// the kernel's peer credentials. No host address or TCP fallback is accepted.
package enum LocalSocket {
    private static func address(_ path: String, _ operation: (UnsafePointer<sockaddr>, socklen_t) -> Int32) throws -> Int32 {
        var address = sockaddr_un()
        let bytes = Array(path.utf8) + [0]
        guard !path.isEmpty, !path.utf8.contains(0), bytes.count <= MemoryLayout.size(ofValue: address.sun_path) else {
            throw Usage("Use a Unix socket path of 1...103 UTF-8 bytes")
        }
        address.sun_family = sa_family_t(AF_UNIX)
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size)
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes) }
        let length = socklen_t(address.sun_len)
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { operation($0, length) }
        }
    }

    private static func descriptor() throws -> Int32 {
        let fd = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard fd >= 0 else { throw usage("Cannot create a socket") }
        _ = fcntl(fd, F_SETFD, FD_CLOEXEC)
        return fd
    }

    private static func usage(_ message: String) -> Usage {
        Usage("\(message) (\(String(cString: strerror(errno))))")
    }

    package static func sameUser(_ fd: Int32) -> Bool {
        var user: uid_t = 0, group: gid_t = 0
        return getpeereid(fd, &user, &group) == 0 && user == geteuid()
    }

    package static func connect(_ path: String) throws -> Int32 {
        let fd = try descriptor()
        do {
            guard try address(path, { Darwin.connect(fd, $0, $1) }) == 0 else {
                throw usage("Cannot connect to irodori-mcp. Check --listen and the socket path")
            }
            guard sameUser(fd) else { throw Usage("The server belongs to a different user") }
            return fd
        } catch {
            close(fd)
            throw error
        }
    }

    private static func removeStale(_ path: String) throws {
        var old = stat()
        if lstat(path, &old) != 0 {
            guard errno == ENOENT else { throw usage("Cannot inspect the socket") }
            return
        }
        guard old.st_mode & S_IFMT == S_IFSOCK, old.st_uid == geteuid() else {
            throw Usage("Refusing to replace an existing file or another user's socket")
        }
        let probe = try descriptor()
        defer { close(probe) }
        let result = try address(path) { Darwin.connect(probe, $0, $1) }
        var current = stat()
        guard result != 0, errno == ECONNREFUSED,
              lstat(path, &current) == 0, current.st_dev == old.st_dev, current.st_ino == old.st_ino,
              unlink(path) == 0 else {
            throw Usage("Socket is in use. Connect with --connect or choose a different --listen path.")
        }
    }

    package final class Listener {
        package let fd: Int32
        private let path: String
        private let inode: ino_t
        private let device: dev_t

        package init(_ path: String) throws {
            self.path = path
            _ = try address(path) { _, _ in 0 }
            let parent = URL(fileURLWithPath: path).deletingLastPathComponent()
            try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try removeStale(path)
            let handle = try descriptor()
            do {
                let result = try address(path) { addr, size in
                    let previous = umask(0o177)
                    defer { umask(previous) }
                    return Darwin.bind(handle, addr, size)
                }
                guard result == 0 else { throw usage("Cannot bind the socket") }
                var details = stat()
                guard lstat(path, &details) == 0, details.st_uid == geteuid(), details.st_mode & S_IFMT == S_IFSOCK,
                      Darwin.listen(handle, 16) == 0, fcntl(handle, F_SETFL, O_NONBLOCK) == 0 else {
                    throw usage("Cannot listen on the socket")
                }
                fd = handle
                inode = details.st_ino
                device = details.st_dev
            } catch {
                close(handle)
                throw error
            }
        }

        deinit {
            close(fd)
            var info = stat()
            if lstat(path, &info) == 0, info.st_ino == inode, info.st_dev == device {
                unlink(path)
            }
        }
    }
}
