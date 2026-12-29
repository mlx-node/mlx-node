import LegatoKit
import SwiftUI

/// One suggestion: the sentence with its change, why, and what the person can do.
struct SuggestionCard: View {
  let pieces: [Correction.Piece]
  let kind: Correction.Kind
  let reason: String
  /// The words that "Always keep" offers.
  var words: [String] = []
  /// Shows the change with a few words around it only.
  var isShort = true
  let fix: () -> Void
  let skip: () -> Void
  var keep: ((String) -> Void)?
  var close: (() -> Void)?

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        DiffText(pieces: isShort ? pieces.around(48) : pieces)
          .font(.ui(.body)).lineSpacing(4)
          .fixedSize(horizontal: false, vertical: true)
          .frame(maxWidth: .infinity, alignment: .leading)
        if let close {
          Button(action: close) {
            LegatoIcon("xmark", size: 15).frame(width: 32, height: 32).contentShape(.rect)
          }
          .buttonStyle(.row)
          .foregroundStyle(Theme.tertiary)
          .accessibilityLabel("Close")
          .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
        }
      }
      SuggestionReason(kind: kind, reason: reason).padding(.top, 8)
      HStack(spacing: 8) {
        if let keep, !words.isEmpty { KeepMenu(words: words, keep: keep) }
        Spacer(minLength: 0)
        Button("Skip", action: skip).buttonStyle(.portato(.secondary, wide: false, scales: true))
        Button("Fix", action: fix).buttonStyle(.portato(.primary, wide: false, scales: true))
      }
      .padding(.top, 12)
    }
    .padding(16)
    .card()
    .foregroundStyle(Theme.foreground)
  }
}

/// What kind of suggestion it is, in its color, and the reason behind it.
struct SuggestionReason: View {
  let kind: Correction.Kind
  let reason: String

  var body: some View {
    let name = Text(kind.name).foregroundStyle(kind.tone.color).font(.ui(.footnote, .medium))
    Group {
      if reason.isEmpty { name } else { Text("\(name)  \(Text(reason).foregroundStyle(Theme.secondary))") }
    }
    .font(.ui(.footnote))
    .fixedSize(horizontal: false, vertical: true)
  }
}

private struct KeepMenu: View {
  let words: [String]
  let keep: (String) -> Void

  var body: some View {
    Menu {
      ForEach(words, id: \.self) { word in
        Button("Always keep “\(word)”", systemImage: "character.book.closed") { keep(word) }
      }
    } label: {
      LegatoIcon("ellipsis", size: 20).foregroundStyle(Theme.secondary)
        .frame(width: 44, height: 44, alignment: .leading).contentShape(.rect)
    }
    .accessibilityLabel("More")
  }
}

nonisolated extension [Correction.Piece] {
  /// The changes with about `length` characters of the sentence on each side.
  func around(_ length: Int) -> [Correction.Piece] {
    guard contains(where: { $0.change != .same }) else { return self }
    return enumerated().map { index, piece in
      guard piece.change == .same else { return piece }
      let (isFirst, isLast) = (index == 0, index == count - 1)
      let limit = isFirst || isLast ? length : length * 2
      guard piece.text.count > limit + 12 else { return piece }
      let head = isFirst ? "" : piece.text.startWords(length)
      let tail = isLast ? "" : piece.text.endWords(length)
      return Correction.Piece(.same, head + "…" + tail)
    }
  }
}

nonisolated extension String {
  /// Whole words from the start, at most `length` characters.
  fileprivate func startWords(_ length: Int) -> String {
    let part = prefix(length)
    return part.lastIndex(where: \.isWhitespace).map { String(part[..<$0]) } ?? String(part)
  }

  fileprivate func endWords(_ length: Int) -> String {
    let part = suffix(length)
    return part.firstIndex(where: \.isWhitespace).map { String(part[index(after: $0)...]) } ?? String(part)
  }
}
