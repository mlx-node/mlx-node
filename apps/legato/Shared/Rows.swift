import SwiftUI

/// Rows in one card, with a quiet title above and a note below.
struct RowGroup<Rows: View, Note: View>: View {
  let title: String?
  let rows: Rows
  let note: Note

  init(_ title: String? = nil, @ViewBuilder rows: () -> Rows, @ViewBuilder note: () -> Note = { EmptyView() }) {
    self.title = title
    self.rows = rows()
    self.note = note()
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let title { GroupLabel(title: title).padding(.horizontal, 4) }
      VStack(alignment: .leading, spacing: 0) { rows }.card()
      note.font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(.horizontal, 4)
        .fixedSize(horizontal: false, vertical: true)
    }
  }
}

struct RowLine: View {
  #if os(macOS)
    var body: some View { Theme.borderSubtle.frame(height: 1).accessibilityHidden(true) }
  #else
    var body: some View { Divider().overlay(Theme.border) }
  #endif
}

extension View {
  func row() -> some View {
    #if os(macOS)
      let (edge, height) = (CGSize(width: 14, height: 9), 42.0)
    #else
      let (edge, height) = (CGSize(width: 16, height: 12), 50.0)
    #endif
    return padding(.horizontal, edge.width).padding(.vertical, edge.height)
      .frame(maxWidth: .infinity, minHeight: height, alignment: .leading)
      .contentShape(.rect)
  }
}

/// An action in a card of rows.
struct ButtonRow: View {
  let title: String
  let symbol: String
  var tone = Theme.foreground
  let act: () -> Void

  #if os(macOS)
    private static let icon: CGFloat = 16
  #else
    private static let icon: CGFloat = 18
  #endif

  init(_ title: String, symbol: String, tone: Color = Theme.foreground, act: @escaping () -> Void) {
    self.title = title
    self.symbol = symbol
    self.tone = tone
    self.act = act
  }

  var body: some View {
    Button(action: act) {
      HStack(spacing: 12) {
        LegatoIcon(symbol, size: Self.icon).iconColumn(22)
        Text(title)
      }
      .foregroundStyle(tone)
      .row()
    }
    .buttonStyle(.row)
  }
}

/// One step of a list of things to do.
struct NumberedStep: View {
  let number: Int
  let text: LocalizedStringKey
  /// For a text with a symbol in it: VoiceOver leaves the symbol out.
  var spoken: LocalizedStringKey?

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      Text("\(number)").font(.ui(.footnote, .medium)).monospacedDigit().foregroundStyle(Theme.tertiary)
        .iconColumn(14)
      Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.foreground)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityLabel(Text(spoken ?? text))
    }
    .accessibilityElement(children: .combine)
  }
}
