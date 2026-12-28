import Foundation
import Observation

/// The names that the app and its extensions share.
public enum LegatoGroup {
  public static let id = "group.ai.mlxnode.legato"
}

/// The settings in a file. On the iPhone it is in the app group: the app writes it; an extension reads it, and the
/// keyboard can only write with Full Access. On a Mac it is in the folder of the app.
@MainActor @Observable
public final class SettingsStore {
  public var settings: WritingSettings {
    didSet { if settings != oldValue, !isReading { save() } }
  }

  @ObservationIgnored private let file: URL?
  /// The new value came from the file. To write it back could undo a change that the other process makes now.
  @ObservationIgnored private var isReading = false

  /// `file` nil: the settings live in memory only, as in a preview or a test.
  public init(file: URL?) {
    self.file = file
    settings = Self.read(file) ?? WritingSettings()
  }

  #if os(macOS)
    /// The settings of the Mac app, in `~/Library/Application Support/Legato`. Not in an app group: a Mac asks the
    /// person before an app may read one.
    public static func shared() -> SettingsStore {
      shared(in: .applicationSupportDirectory.appending(path: "Legato", directoryHint: .isDirectory))
    }

    /// Makes `folder` when it is missing.
    public static func shared(in folder: URL) -> SettingsStore {
      try? FileManager.default.createDirectory(
        at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
      return SettingsStore(file: folder.appending(path: "settings.json"))
    }
  #else
    public static func shared() -> SettingsStore {
      let folder = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: LegatoGroup.id)
      return SettingsStore(file: folder?.appending(path: "settings.json"))
    }
  #endif

  /// Reads what another process changed.
  public func reload() {
    guard let new = Self.read(file), new != settings else { return }
    isReading = true
    defer { isReading = false }
    settings = new
  }

  private static func read(_ file: URL?) -> WritingSettings? {
    guard let file, let data = try? Data(contentsOf: file) else { return nil }
    return try? JSONDecoder().decode(WritingSettings.self, from: data)
  }

  private func save() {
    guard let file, let data = try? JSONEncoder().encode(settings) else { return }
    try? data.write(to: file, options: [.atomic, .completeFileProtectionUntilFirstUserAuthentication])
  }
}
