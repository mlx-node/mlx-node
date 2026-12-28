import Foundation
import LegatoKit

/// Tells the app that the keyboard is on. It has no text of the person.
nonisolated struct KeyboardNote: Codable {
  var hasFullAccess: Bool
  /// Seconds since 1970.
  var seenAt: Double

  /// Only a keyboard with Full Access can write to the app group.
  static func write() {
    guard let folder = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: LegatoGroup.id),
      let data = try? JSONEncoder().encode(KeyboardNote(hasFullAccess: true, seenAt: Date.now.timeIntervalSince1970))
    else { return }
    try? data.write(to: folder.appending(path: "keyboard.json"), options: .atomic)
  }
}
