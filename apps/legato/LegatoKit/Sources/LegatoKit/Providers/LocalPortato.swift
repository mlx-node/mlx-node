import Foundation
import PortatoKit

#if os(macOS)
  import AppKit
#endif

/// Portato on this Mac. It writes the address and the token of its engine to a file for programs of the same person, so
/// nobody has to pair. Only the Mac app has one.
public struct LocalPortato: Sendable {
  /// ``WritingSettings/hostId`` for it. The id of a paired computer has 32 hex digits.
  public static let hostId = "this-mac"
  public static let bundleId = "ai.mlxnode.desktop"

  /// What a view shows about it.
  public struct Status: Sendable, Equatable {
    /// Portato runs, and its engine takes requests.
    public var isReady: Bool
    /// Portato uses the engine of this other computer, so the texts go there.
    public var remoteName: String?

    public init(isReady: Bool, remoteName: String? = nil) {
      self.isReady = isReady
      self.remoteName = remoteName
    }
  }

  private let file: URL
  private let isOpen: @Sendable () -> Bool

  /// `file` is another place in a test. `isOpen` says whether the app runs.
  public init(file: URL, isOpen: @escaping @Sendable () -> Bool) {
    self.file = file
    self.isOpen = isOpen
  }

  #if os(macOS)
    public init() {
      self.init(
        file: .homeDirectory.appending(path: ".mlx-node/desktop/inference.json"),
        isOpen: { !NSRunningApplication.runningApplications(withBundleIdentifier: Self.bundleId).isEmpty })
    }
  #endif

  /// Reads the file. It is small, so a view can call this.
  public var status: Status {
    let endpoint = endpoint()
    return Status(isReady: endpoint != nil, remoteName: endpoint?.remoteName)
  }

  /// The status now, and then each change of it. End the task to stop. For a page that shows it, while it is open.
  public func changes(every pause: Duration = .seconds(1)) -> AsyncStream<Status> {
    AsyncStream { sink in
      let task = Task {
        var last: Status?
        while !Task.isCancelled {
          let now = status
          if now != last { sink.yield(now) }
          last = now
          try? await Task.sleep(for: pause)
        }
        sink.finish()
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  /// Waits for the engine after "Open Portato". Portato starts it by itself, unless the person turned that off. False:
  /// `limit` is over, or the task ended.
  public func waitUntilReady(upTo limit: Duration = .seconds(60), every pause: Duration = .milliseconds(500)) async
    -> Bool
  {
    let end = ContinuousClock.now + limit
    while !Task.isCancelled {
      if status.isReady { return true }
      if ContinuousClock.now >= end { return false }
      try? await Task.sleep(for: pause)
    }
    return false
  }

  // MARK: The words of a problem

  /// The name in a problem of the app, such as ``WritingProblem/hostAway(name:)``.
  static let appName = "Portato"
  /// The name in a problem of its engine, such as ``WritingProblem/engineOff(name:)``.
  static let placeName = "this Mac"

  /// Nil: the engine takes requests, as far as the file says.
  var problem: WritingProblem? { endpoint() == nil ? closed : nil }

  /// Nobody answers. An app that runs has its engine off, or starts it now.
  var closed: WritingProblem { isOpen() ? .engineOff(name: Self.placeName) : .hostAway(name: Self.appName) }

  // MARK: The file

  /// Where the engine listens. Never store the token, and never write it to a log.
  struct Endpoint: Sendable, Equatable {
    var address: String
    var token: String
    var remoteName: String?
    /// The model that a new chat starts with while none is loaded.
    var startModel: String?

    /// The names for a problem of the app and of its engine.
    var appName: String {
      // It begins a sentence, and the other one stands in the middle.
      remoteName == LocalPortato.unnamed ? "Another computer" : remoteName ?? LocalPortato.appName
    }
    var placeName: String { remoteName ?? LocalPortato.placeName }
  }

  private static let largest = 4 * 1024 * 1024

  /// Nil when there is no file, when another person could have written or read it, or when its process ended.
  func endpoint() -> Endpoint? {
    // The checks are on the open file: a path can mean another file a moment later. Without `O_NONBLOCK`, a pipe in its
    // place would wait for ever.
    let descriptor = open(file.path(percentEncoded: false), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
    guard descriptor >= 0 else { return nil }
    let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    var info = stat()
    guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_uid == getuid(),
      info.st_mode & 0o077 == 0, info.st_size <= Self.largest,
      let data = try? handle.readToEnd(), let json = try? JSON(data: data)
    else { return nil }
    guard json.version.double == 1, let address = json.url.string, Self.isLoopback(address),
      let token = json.token.string, WebProblem.isUsable(token), let pid = json.pid.int, Self.isAlive(pid)
    else { return nil }
    let start = json.startModel.string.flatMap { $0.isEmpty ? nil : $0 }
    return Endpoint(address: address, token: token, remoteName: Self.remoteName(json), startModel: start)
  }

  /// Exactly `http://127.0.0.1:<port>`.
  private static func isLoopback(_ address: String) -> Bool {
    let start = "http://127.0.0.1:"
    guard address.hasPrefix(start) else { return false }
    let port = address.dropFirst(start.count)
    return port.allSatisfy(\.isASCII) && UInt16(port).map { $0 > 0 && String($0) == port } == true
  }

  private static func isAlive(_ pid: Int) -> Bool {
    guard pid > 0, let pid = pid_t(exactly: pid) else { return false }
    return kill(pid, 0) == 0 || errno == EPERM
  }

  static let unnamed = "another computer"

  /// A computer without a name is still another computer. Portato up to 0.0.38 does not write `remote`: the models of
  /// another computer then have a path that no disk of a Mac has.
  private static func remoteName(_ file: JSON) -> String? {
    guard file.remote.object != nil else {
      return file.models.array.contains { $0.path.string?.hasPrefix("/remote/") == true } ? unnamed : nil
    }
    let name = String((file.remote.name.string ?? "").filter { !$0.isNewline }.prefix(80))
    return name.contains { !$0.isWhitespace } ? name : unnamed
  }
}

extension WritingProblem {
  /// Portato on this Mac is not open, so "Open Portato" helps.
  public var isPortatoClosed: Bool { self == .hostAway(name: LocalPortato.appName) }

  /// The problem is on this Mac, and not on "that computer".
  public var isOnThisMac: Bool {
    switch self {
    case .hostAway(let name), .engineOff(let name), .engineStarting(let name), .noModel(let name):
      name == LocalPortato.appName || name == LocalPortato.placeName
    default: false
    }
  }
}
