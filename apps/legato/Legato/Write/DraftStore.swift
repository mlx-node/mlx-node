import Foundation
import Observation

struct Draft: Codable, Identifiable, Hashable {
  var id = UUID()
  var text = ""
  var changed = Date.now
  /// The suggestions that were open when the person left the text.
  var openCount = 0

  var title: String {
    let line = text.split(whereSeparator: \.isNewline).first { !$0.allSatisfy(\.isWhitespace) }
    return line.map { $0.trimmingCharacters(in: .whitespaces) } ?? ""
  }
  /// The words behind the first line.
  var rest: String {
    let lines = text.split(whereSeparator: \.isNewline).filter { !$0.allSatisfy(\.isWhitespace) }
    return lines.dropFirst().prefix(3).joined(separator: " ")
  }
  var isEmpty: Bool { text.allSatisfy(\.isWhitespace) }
}

/// The drafts, one file for each, newest first. The files are closed while the device is locked.
@MainActor @Observable
final class DraftStore {
  private(set) var drafts: [Draft] = []

  @ObservationIgnored private let folder: URL?
  @ObservationIgnored private var saves: [Draft.ID: Task<Void, Never>] = [:]
  private static let pause = Duration.milliseconds(600)

  /// `folder` nil: the drafts live in memory only.
  init(folder: URL?, drafts: [Draft] = []) {
    self.folder = folder
    self.drafts = drafts
    if folder != nil { reload() }
  }

  static func own() -> DraftStore {
    DraftStore(folder: URL.applicationSupportDirectory.appending(path: "Drafts", directoryHint: .isDirectory))
  }

  subscript(id: Draft.ID) -> Draft? { drafts.first { $0.id == id } }

  /// Reads the files again. A file that cannot be read now, as on a locked device, stays where it is.
  func reload() {
    guard let folder else { return }
    let files = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
    let known = Set(drafts.map(\.id))
    let new = (files ?? []).filter { $0.pathExtension == "json" }.compactMap { file -> Draft? in
      guard let id = UUID(uuidString: file.deletingPathExtension().lastPathComponent), !known.contains(id),
        let data = try? Data(contentsOf: file)
      else { return nil }
      return try? JSONDecoder().decode(Draft.self, from: data)
    }
    guard !new.isEmpty else { return }
    drafts = (drafts + new).sorted { $0.changed > $1.changed }
  }

  func add(_ text: String = "") -> Draft {
    let draft = Draft(text: text)
    drafts.insert(draft, at: 0)
    if !draft.isEmpty { save(draft.id) }
    return draft
  }

  func change(_ id: Draft.ID, text: String) {
    guard let index = drafts.firstIndex(where: { $0.id == id }), drafts[index].text != text else { return }
    drafts[index].text = text
    drafts[index].changed = .now
    saveSoon(id)
  }

  func note(_ id: Draft.ID, openCount: Int) {
    guard let index = drafts.firstIndex(where: { $0.id == id }), drafts[index].openCount != openCount else { return }
    drafts[index].openCount = openCount
    saveSoon(id)
  }

  /// The person left the text: an empty one goes away.
  func close(_ id: Draft.ID) {
    guard let draft = self[id] else { return }
    if draft.isEmpty { _ = remove(id) } else { save(id) }
    drafts.sort { $0.changed > $1.changed }
  }

  /// The draft that went away, for ``restore(_:)``.
  func remove(_ id: Draft.ID) -> Draft? {
    guard let index = drafts.firstIndex(where: { $0.id == id }) else { return nil }
    saves.removeValue(forKey: id)?.cancel()
    if let file = file(id) { try? FileManager.default.removeItem(at: file) }
    return drafts.remove(at: index)
  }

  func restore(_ draft: Draft) {
    guard self[draft.id] == nil else { return }
    drafts.append(draft)
    drafts.sort { $0.changed > $1.changed }
    save(draft.id)
  }

  /// Writes what still waits, before the app goes to the background.
  func saveAll() { for id in saves.keys { save(id) } }

  private func saveSoon(_ id: Draft.ID) {
    guard folder != nil else { return }
    saves[id]?.cancel()
    saves[id] = Task { [weak self] in
      try? await Task.sleep(for: Self.pause)
      if !Task.isCancelled { self?.save(id) }
    }
  }

  private func save(_ id: Draft.ID) {
    saves.removeValue(forKey: id)?.cancel()
    guard let draft = self[id], let folder, let file = file(id), let data = try? JSONEncoder().encode(draft) else {
      return
    }
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    try? data.write(to: file, options: [.atomic, .completeFileProtection])
  }

  private func file(_ id: Draft.ID) -> URL? { folder?.appending(path: "\(id.uuidString).json") }
}
