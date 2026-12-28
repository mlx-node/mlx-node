import Foundation
import LegatoKit

/// The Translate sheet writes when it opened, so that the app knows that the person picked Legato in Settings.
nonisolated enum TranslateNote {
  static let file = "translate.json"

  static func write() {
    guard let folder = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: LegatoGroup.id),
      let data = try? JSONEncoder().encode(["date": Date.now])
    else { return }
    try? data.write(to: folder.appending(path: file), options: .atomic)
  }
}
