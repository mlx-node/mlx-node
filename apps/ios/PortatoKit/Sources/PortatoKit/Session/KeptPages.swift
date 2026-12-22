import Foundation
import Observation

/// A copy of a view on this device. It does not follow the chat any more.
public struct KeptPage: Sendable, Equatable, Identifiable {
  public let id: String
  public let title: String
  public let keptAt: Date
  public let hostId: String
  public let hostName: String
  /// Where it comes from: the conversation, and the key of its fence.
  let conversation: String
  public private(set) var fence: UiFenceState

  static let version = 1.0

  init(
    id: String = UUID().uuidString.lowercased(), title: String, keptAt: Date = .now, host: SavedHost,
    conversation: String, fence: UiFenceState
  ) {
    self.init(
      id: id, title: title, keptAt: keptAt, hostId: host.id, hostName: host.name, conversation: conversation,
      fence: fence)
  }

  private init(
    id: String, title: String, keptAt: Date, hostId: String, hostName: String, conversation: String,
    fence: UiFenceState
  ) {
    (self.id, self.title, self.keptAt, self.hostId) = (id, title, keptAt, hostId)
    (self.hostName, self.conversation, self.fence) = (hostName, conversation, fence)
  }

  /// Nil for a file of a newer app and for one that is not whole.
  init?(_ json: JSON) {
    guard json.version.double == Self.version, let id = json.id.string, let keptAt = json.keptAt.date,
      let host = json.host.id.string, let fence = UiFenceState(json.fence)
    else { return nil }
    self.init(
      id: id, title: json.title.string ?? "", keptAt: keptAt, hostId: host, hostName: json.host.name.string ?? "",
      conversation: json.conversation.string ?? "", fence: fence)
  }

  var json: JSON {
    [
      "version": .number(Self.version), "id": .string(id), "title": .string(title),
      "keptAt": .number((keptAt.timeIntervalSince1970 * 1000).rounded()),
      "host": ["id": .string(hostId), "name": .string(hostName)], "conversation": .string(conversation),
      "fence": fence.json,
    ]
  }

  /// Whether a control with this name works here: only the computer can work out what follows from the others.
  public func canSet(_ name: String) -> Bool { !fence.meta.reads.contains(name) }

  /// It has a control or a button that works only in the chat.
  public var needsChat: Bool {
    fence.drawn.contains { node in
      switch node.tag {
      case "Button", "Choice": true
      default: node.props["bind"]?.string.map { !canSet($0) } ?? false
      }
    }
  }

  mutating func set(_ name: String, _ value: JSON) {
    let live = fence.live ?? UiLive()
    var values = live.values
    values[name] = value
    fence.live = UiLive(values: values, sent: live.sent)
  }
}

/// The files of the kept pages, one for each.
struct KeptPageFiles: Sendable {
  let folder: URL

  static var standard: KeptPageFiles { KeptPageFiles(folder: .applicationSupportDirectory.appending(path: "Pages")) }

  private func file(_ id: String) -> URL { folder.appending(path: "\(id).json") }

  /// `isWhole`: every file could be opened. A locked device opens none.
  func read() -> (pages: [KeptPage], isWhole: Bool) {
    let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
    var pages: [KeptPage] = [], isWhole = true
    for name in names where name.hasSuffix(".json") {
      guard let data = try? Data(contentsOf: folder.appending(path: name)) else {
        isWhole = false
        continue
      }
      if let json = try? JSON(data: data), let page = KeptPage(json), "\(page.id).json" == name { pages.append(page) }
    }
    return (pages, isWhole)
  }

  func write(_ page: KeptPage) throws {
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try page.json.encodedData().write(to: file(page.id), options: [.atomic, .completeFileProtectionUnlessOpen])
  }

  func remove(_ id: String) { try? FileManager.default.removeItem(at: file(id)) }
}

/// The views that the person keeps on this device, to read them with no connection.
@MainActor @Observable
public final class KeptPages {
  /// The newest first.
  public private(set) var pages: [KeptPage] = []

  @ObservationIgnored private let files: KeptPageFiles
  @ObservationIgnored private let clock: any Clock<Duration>
  @ObservationIgnored private var isWhole = false
  /// Pages with a value that their file does not have yet.
  @ObservationIgnored private var changed: Set<String> = []
  @ObservationIgnored private var writing: Task<Void, Never>?
  static let pause = Duration.milliseconds(400)

  public struct Failure: Error, Equatable {
    public let message = "This page could not be kept. Check the free space on this device."
  }

  public convenience init() { self.init(files: .standard) }

  init(files: KeptPageFiles, clock: any Clock<Duration> = ContinuousClock()) {
    self.files = files
    self.clock = clock
    read()
    // The app can end while the demo is open.
    forget(SavedHost.demo.id)
  }

  /// The kept copy of this view, if there is one.
  public func copy(of fence: UiFenceState, conversation: String, host: SavedHost) -> KeptPage? {
    guard let key = fence.meta.key else { return nil }
    return pages.first { $0.fence.meta.key == key && $0.conversation == conversation && $0.hostId == host.id }
  }

  @discardableResult
  public func keep(_ fence: UiFenceState, conversation: String, host: SavedHost) throws(Failure) -> KeptPage {
    if let page = copy(of: fence, conversation: conversation, host: host) { return page }
    let page = KeptPage(title: fence.pageTitle, host: host, conversation: conversation, fence: fence)
    do { try files.write(page) } catch { throw Failure() }
    pages.insert(page, at: 0)
    return page
  }

  public func remove(_ id: String) {
    changed.remove(id)
    files.remove(id)
    pages.removeAll { $0.id == id }
  }

  public func forget(_ host: String) {
    readAgain()
    for page in pages where page.hostId == host { remove(page.id) }
  }

  /// A control of a kept page moved. A name that an expression reads keeps its value.
  public func set(_ id: String, _ name: String, _ value: JSON) {
    guard let at = pages.firstIndex(where: { $0.id == id }), pages[at].canSet(name) else { return }
    pages[at].set(name, value)
    changed.insert(id)
    if writing == nil {
      writing = Task { [clock] in
        try? await clock.sleep(for: Self.pause)
        save()
      }
    }
  }

  /// Writes what waits.
  public func save() {
    writing?.cancel()
    writing = nil
    for page in pages where changed.contains(page.id) {
      if (try? files.write(page)) != nil { changed.remove(page.id) }
    }
  }

  /// The device was locked when the app read the files.
  public func readAgain() { if !isWhole { read() } }

  private func read() {
    let found = files.read()
    isWhole = found.isWhole
    let known = Set(pages.map(\.id))
    pages = (pages + found.pages.filter { !known.contains($0.id) }).sorted { ($0.keptAt, $0.id) > ($1.keptAt, $1.id) }
  }
}
