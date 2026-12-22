import Foundation

/// The file of the last export, for the share sheet. An app that got it can still read it after the sheet is closed, so
/// it stays until the next export, the next start of this app, or the end of a pairing.
public enum PersonalExport {
  public static let folder = FileManager.default.temporaryDirectory.appending(path: "personal-export")
  public static func remove() { try? FileManager.default.removeItem(at: folder) }
}

/// The last known lists of one computer, on this phone, for the time without a link. It has the person's notes: the
/// file is closed while the phone is locked, it is in no backup, and it goes with the pairing.
struct PersonalCopy: Sendable {
  let file: URL

  /// Nil when the phone has no place for it.
  init?(host: String, folder: URL? = Self.folder) {
    guard HostProof.isHostId(host), let folder else { return nil }
    file = folder.appending(path: "\(host).json")
  }

  static var folder: URL? {
    let support = try? FileManager.default.url(
      for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
    return support?.appending(path: "Personal", directoryHint: .isDirectory)
  }

  func read() -> JSON? { (try? Data(contentsOf: file)).flatMap { try? JSON(data: $0) } }

  func write(_ json: JSON) {
    var folder = file.deletingLastPathComponent()
    try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    #if canImport(Darwin)
      var values = URLResourceValues()
      values.isExcludedFromBackup = true
      try? folder.setResourceValues(values)
      let options: Data.WritingOptions = [.atomic, .completeFileProtection]
    #else
      let options: Data.WritingOptions = [.atomic]
    #endif
    try? json.encodedData().write(to: file, options: options)
  }

  func remove() { try? FileManager.default.removeItem(at: file) }
}
