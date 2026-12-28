import LegatoKit
import SwiftUI

/// A corrected sentence in one text: the old words struck, the new ones after them.
struct DiffText: View {
  let pieces: [Correction.Piece]

  init(_ correction: Correction) { pieces = correction.pieces }
  init(pieces: [Correction.Piece]) { self.pieces = pieces }

  var body: some View {
    Text(Self.attributed(pieces)).accessibilityLabel(Self.spoken(pieces))
  }

  nonisolated static func attributed(_ pieces: [Correction.Piece]) -> AttributedString {
    var last = Correction.Piece.Change.same
    return pieces.reduce(into: AttributedString()) { text, piece in
      // Without a gap the struck word and the new one read as one word.
      let isBeside = last == .removed && piece.change == .added && piece.text.first?.isWhitespace == false
      if isBeside { text += AttributedString("\u{2009}") }
      last = piece.change
      var run = AttributedString(piece.text)
      switch piece.change {
      case .same: run.foregroundColor = Theme.foreground
      case .removed:
        run.foregroundColor = Theme.danger
        run.strikethroughStyle = Text.LineStyle(pattern: .solid, color: Theme.danger.opacity(0.7))
      case .added:
        run.foregroundColor = Theme.success
        run.backgroundColor = Tone.success.fill
      }
      text += run
    }
  }

  /// VoiceOver does not say what is struck.
  nonisolated static func spoken(_ pieces: [Correction.Piece]) -> String {
    pieces.map { piece in
      switch piece.change {
      case .same: piece.text
      case .removed: ", remove \(piece.text), "
      case .added: ", write \(piece.text), "
      }
    }
    .joined()
  }
}
