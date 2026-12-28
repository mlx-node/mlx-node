import LegatoKeys
import LegatoKit
import SwiftUI

/// The actions that are on, and free words.
struct ActionsPanel: View {
  let model: KeyboardModel
  @Environment(\.dynamicTypeSize) private var type

  private var isEmpty: Bool { model.source?.text.allSatisfy(\.isWhitespace) ?? true }

  var body: some View {
    ScrollView {
      VStack(spacing: 8) {
        Button { model.openPrompt() } label: {
          HStack(spacing: 10) {
            Image(systemName: "text.cursor").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
            Text("Tell it what to do").font(.ui(.body)).foregroundStyle(Theme.secondary)
            Spacer(minLength: 0)
          }
          .padding(.horizontal, 14)
          .padding(.vertical, 10)
          .frame(minHeight: 44)
          .card(radius: Theme.controlRadius)
          .contentShape(.rect)
        }
        .buttonStyle(.press)
        let width: CGFloat = type.isAccessibilitySize ? 160 : 104
        LazyVGrid(columns: [GridItem(.adaptive(minimum: width), spacing: 8)], spacing: 8) {
          ForEach(model.actions) { action in
            Tile(action: action) { model.start(action) }
          }
        }
      }
      .padding(.horizontal, 8)
      .padding(.vertical, 2)
      .disabled(isEmpty)
      .opacity(isEmpty ? 0.45 : 1)
    }
    .scrollBounceBehavior(.basedOnSize)
  }

  private struct Tile: View {
    let action: WritingAction
    let start: () -> Void

    var body: some View {
      Button(action: start) {
        VStack(spacing: 3) {
          Image(systemName: action.symbol).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).frame(height: 18)
          Text(action.shownName).font(.ui(.caption, .medium)).lines(1).minimumScaleFactor(0.85)
        }
        .padding(.horizontal, 6)
        .padding(.vertical, 5)
        .frame(maxWidth: .infinity, minHeight: 47)
        .card(radius: Theme.controlRadius)
        .contentShape(.rect)
      }
      .buttonStyle(.press)
    }
  }
}

extension KeyboardModel {
  /// "Selection · 12 words"
  var scope: String {
    guard let source else { return "Select one sentence first" }
    guard !source.text.allSatisfy(\.isWhitespace) else { return "Write something first" }
    let (words, signs) = WordScanner.count(source.text)
    let count = signs > words ? "\(signs + words) characters" : words == 1 ? "1 word" : "\(words) words"
    let name =
      switch source.scope {
      case .sentence: "This sentence"
      case .sentences: "Around the cursor"
      case .selection: "Selection"
      case .cutSelection: "Part of the selection"
      }
    return "\(name) · \(count)"
  }
}
