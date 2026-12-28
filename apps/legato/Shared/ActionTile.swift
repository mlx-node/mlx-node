import LegatoKit
import SwiftUI

nonisolated extension WritingAction {
  /// A person can leave the name empty, and a button without words says nothing.
  var shownName: String { name.allSatisfy(\.isWhitespace) ? "No name" : name }

  /// The color of its symbol in the pill and in the lists of the Mac.
  var tone: Tone {
    switch builtin {
    case .translate: .info
    case .explain, .define: .violet
    case .improve: .success
    case .shorten: .warning
    default: .neutral
    }
  }
}

/// One action to start with a tap.
struct ActionTile: View {
  let action: WritingAction
  let start: () -> Void

  var body: some View {
    Button(action: start) {
      HStack(spacing: 10) {
        Image(systemName: action.symbol).font(.ui(.subheadline)).iconColumn(24).foregroundStyle(Theme.secondary)
        Text(action.shownName).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
          .lines(2).multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .frame(maxWidth: .infinity, minHeight: 56, maxHeight: .infinity)
      .card(radius: Theme.panelRadius)
      .contentShape(.rect(cornerRadius: Theme.panelRadius))
    }
    .buttonStyle(.press)
    .dynamicTypeSize(...DynamicTypeSize.accessibility3)
  }
}

/// The columns of the tiles: two on a phone, one with a large type.
struct ActionGrid<Content: View>: View {
  @ViewBuilder let content: Content
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    LazyVGrid(columns: [GridItem(.adaptive(minimum: type.isAccessibilitySize ? 280 : 150), spacing: 8)], spacing: 8) {
      content
    }
  }
}
