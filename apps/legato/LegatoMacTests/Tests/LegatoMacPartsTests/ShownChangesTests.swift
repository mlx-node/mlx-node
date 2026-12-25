import Foundation
import LegatoKit
import Testing

@testable import LegatoMacParts

struct ShownChangesTests {
  private let changes = ShownChanges([
    .init(.same, "I "), .init(.removed, "have went"), .init(.added, "went"), .init(.same, " home."),
  ])

  private func copied(_ marked: String) -> String {
    let shown = changes.parts.map(\.text).joined() as NSString
    return changes.newText(in: [shown.range(of: marked)])
  }

  @Test func aCopyHasNoStruckWordsAndNoGap() {
    #expect(changes.parts.map(\.text).joined() == "I have went\u{2009}went home.")
    #expect(copied("I have went\u{2009}went home.") == "I went home.")
    #expect(copied("went\u{2009}went ho") == "went ho")
    #expect(copied("have") == "")
  }

  /// The person can have written the same thin space.
  @Test func aGapOfTheTextStays() {
    let changes = ShownChanges([.init(.same, "21\u{2009}°C "), .init(.added, "now")])
    #expect(changes.newText(in: [NSRange(location: 0, length: 9)]) == "21\u{2009}°C now")
  }
}
