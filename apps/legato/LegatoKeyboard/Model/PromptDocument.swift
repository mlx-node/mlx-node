import Foundation
import LegatoKeys
import Observation

/// The line "Tell it what to do" in the bar. The keys type into it as into any text field.
@Observable final class PromptDocument: TextDocument {
  let id = UUID()
  /// Nobody else changes it.
  let states = 0
  private(set) var text = ""
  /// In characters from the end.
  private(set) var distance = 0

  var head: String { String(text.dropLast(distance)) }
  var tail: String { String(text.suffix(distance)) }

  var before: String? { head }
  var selected: String? { nil }
  var after: String? { tail }

  func moveCursor(by offset: Int) {
    let way = offset > 0 ? String(decoding: Array(tail.utf16).prefix(offset), as: UTF16.self).count
      : -String(decoding: Array(head.utf16).suffix(-offset), as: UTF16.self).count
    distance = min(max(0, distance - way), text.count)
  }

  func insert(_ new: String) { text = head + new + tail }
  func deleteBackward() { text = head.dropLast() + tail }
}
