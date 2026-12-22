import Foundation
import Observation

/// A picked file that stays open for reading. Without a user it gives the file back, or removes its own copy.
public final class UploadFile: Sendable {
  static let maxBytes = 4_294_967_296
  static let copies = FileManager.default.temporaryDirectory.appending(path: "Uploads", directoryHint: .isDirectory)

  public let name: String
  public let bytes: Int
  private let url: URL
  private let isScoped: Bool
  private let isCopy: Bool

  private init(_ url: URL, isCopy: Bool) {
    self.url = url
    self.isCopy = isCopy
    isScoped = url.startAccessingSecurityScopedResource()
    name = Attachment.safeName(url.lastPathComponent)
    let values = try? url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
    bytes = values?.isRegularFile == true ? values?.fileSize ?? -1 : -1
  }

  deinit {
    if isScoped { url.stopAccessingSecurityScopedResource() }
    if isCopy { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
  }

  /// A file that stays where it is.
  public static func open(_ url: URL) throws(AttachRefusal) -> UploadFile {
    try UploadFile(url, isCopy: false).checked()
  }

  /// A copy of a file that the system takes back.
  public static func copy(_ url: URL) throws(AttachRefusal) -> UploadFile {
    let folder = copies.appending(path: UUID().uuidString, directoryHint: .isDirectory)
    let copy = folder.appending(path: url.lastPathComponent)
    do {
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      try FileManager.default.copyItem(at: url, to: copy)
    } catch {
      try? FileManager.default.removeItem(at: folder)
      throw AttachRefusal(message: "\(Attachment.safeName(url.lastPathComponent)) could not be read.")
    }
    return try UploadFile(copy, isCopy: true).checked()
  }

  /// Removes the copies that an app left when it was closed during an upload. Only for the start of the app.
  public static func removeOldCopies() { try? FileManager.default.removeItem(at: copies) }

  private func checked() throws(AttachRefusal) -> UploadFile {
    switch bytes {
    case ..<0: throw AttachRefusal(message: "\(name) could not be read.")
    case 0: throw AttachRefusal(message: "\(name) is empty.")
    case ...Self.maxBytes: return self
    default: throw AttachRefusal(message: "\(name) is too large. Files can be up to 4 GB.")
    }
  }

  /// The bytes are read when they are used, not now.
  func data() -> Data? { try? Data(contentsOf: url, options: .mappedIfSafe) }

  func read(at offset: Int, count: Int) -> Data? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { try? handle.close() }
    let count = min(count, bytes - offset)
    guard (try? handle.seekToEnd()) == UInt64(bytes), (try? handle.seek(toOffset: UInt64(offset))) != nil,
      let data = try? handle.read(upToCount: count), data.count == count
    else { return nil }
    return data
  }

  /// Nil when the file is gone or has another size now.
  @concurrent
  func chunk(at offset: Int, count: Int) async -> String? { read(at: offset, count: count)?.base64EncodedString() }
}

/// A file that goes to the computer, because it cannot go inside a message.
@MainActor @Observable
public final class Upload: Identifiable {
  public enum State: Sendable, Equatable {
    /// The file is in Chat. It starts in Work.
    case held
    /// Photos still gives the file to the app.
    case loading
    case sending
    /// The link is down. The upload goes on by itself.
    case waiting
    case done(path: String)
    case failed(String)
  }
  /// What is wrong with the file for a message.
  public enum Reason: Sendable { case kind, long, large }

  public nonisolated let id = UUID()
  let reason: Reason
  /// The computer can give the file another name.
  public private(set) var name: String
  /// 0 while Photos loads the file.
  public private(set) var bytes: Int
  public internal(set) var sent = 0
  public internal(set) var state = State.held
  @ObservationIgnored private(set) var file: UploadFile?
  @ObservationIgnored let load: (@Sendable () async throws(AttachRefusal) -> UploadFile)?

  init(_ file: UploadFile, reason: Reason) {
    (self.file, self.reason, name, bytes) = (file, reason, file.name, file.bytes)
    load = nil
  }

  /// A video of Photos, which can take a while until it is on this device.
  public init(video load: @escaping @Sendable () async throws(AttachRefusal) -> UploadFile) {
    (name, bytes, reason, self.load) = ("Video", 0, .kind, load)
  }

  #if DEBUG
    /// A fixed one for a debug screen.
    public init(name: String, bytes: Int, sent: Int, state: State) {
      (self.name, self.bytes, self.sent, self.state, reason, load) = (name, bytes, sent, state, .kind, nil)
    }
  #endif

  public var isDone: Bool { if case .done = state { true } else { false } }
  public var isRunning: Bool { [.loading, .sending, .waiting].contains(state) }
  public var failure: String? { if case .failed(let message) = state { message } else { nil } }

  /// What Chat or Personal says about the file.
  func problem(in place: String) -> String {
    switch reason {
    case .kind: "\(place) cannot read \(name), but Work can."
    case .long: "\(name) is too long for \(place), but Work can open it."
    case .large: "\(name) is too large for \(place), but Work can open it."
    }
  }

  func take(_ file: UploadFile) { (self.file, name, bytes) = (file, file.name, file.bytes) }
  func dropFile() { file = nil }

  func finish(_ kept: JSON, path: String) {
    name = kept.name.string.map(Attachment.safeName) ?? name
    bytes = kept.bytes.int ?? bytes
    sent = bytes
    state = .done(path: path)
    dropFile()
  }

  func fail(_ message: String) {
    state = .failed(message)
    dropFile()
  }

  var json: JSON {
    guard case .done(let path) = state else { return .null }
    return ["kind": "path", "path": .string(path), "bytes": .number(Double(bytes))]
  }
}

extension Upload: Equatable {
  public nonisolated static func == (a: Upload, b: Upload) -> Bool { a === b }
}
