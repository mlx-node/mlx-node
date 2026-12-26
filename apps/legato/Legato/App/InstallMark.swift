import Foundation

/// Something that this install did once: an empty file in the folder of the app. The file goes away with the app, and
/// the Keychain does not. The defaults cannot say it: iOS can start the app before the first unlock after a restart,
/// and they read as empty then. Whether a file is there needs no unlock.
struct InstallMark {
  private let file: URL

  init(_ name: String, in folder: URL = .applicationSupportDirectory) { file = folder.appending(path: name) }

  var isSet: Bool { FileManager.default.fileExists(atPath: file.path) }

  /// False when the file could not be written.
  @discardableResult
  func set() -> Bool {
    if isSet { return true }
    try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    return FileManager.default.createFile(atPath: file.path, contents: nil)
  }
}
