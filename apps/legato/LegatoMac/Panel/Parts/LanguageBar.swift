import LegatoKit
import SwiftUI

/// The language of the text and the one of the translation. The swap turns the answer into the text.
struct LanguageBar: View {
  let model: PanelModel
  @State private var turns = 0.0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let source = model.from ?? model.detected
    HStack(spacing: 0) {
      LanguageMenu(title: "Language of the text", words: from, side: 1) {
        Toggle("Detect it", isOn: Binding(get: { model.from == nil }, set: { _ in model.pickFrom(nil) }))
        Divider()
        LanguageItems(model: model, picked: model.from) { model.pickFrom($0) }
      }
      Button {
        withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) {
          turns += 1
          model.swap()
        }
      } label: {
        Image(systemName: "arrow.left.arrow.right")
          .font(.ui(.footnote, .medium))
          .foregroundStyle(model.canSwap ? Theme.secondary : Theme.tertiary)
          .rotationEffect(.degrees(reduce ? 0 : turns * 180))
          .frame(width: Theme.reach, height: Theme.reach)
          .contentShape(.rect)
      }
      .buttonStyle(.row)
      .disabled(!model.canSwap)
      .help("Swap the languages")
      .accessibilityLabel("Swap the languages")
      .accessibilityHint(source == nil ? "" : "The answer becomes the text")
      LanguageMenu(title: "Into", words: name(model.target), side: -1) {
        LanguageItems(model: model, picked: LanguageChoices.known(model.target)) { model.pickTo($0) }
      }
      Spacer(minLength: 0)
    }
  }

  private var from: String {
    if let from = model.from { return name(from) }
    return model.detected.map { "Detected \(name($0))" } ?? "Detect the language"
  }

  private func name(_ tag: String) -> String { Languages.englishName(LanguageChoices.known(tag) ?? tag) }
}

private struct LanguageMenu<Items: View>: View {
  let title: String
  let words: String
  /// Where the other language is.
  let side: CGFloat
  @ViewBuilder let items: Items

  var body: some View {
    Menu {
      items
    } label: {
      HStack(spacing: 5) {
        ZStack(alignment: .leading) {
          Text(words)
            .id(words)
            .multilineTextAlignment(.leading)
            .transition(Travel(enter: CGSize(width: 24 * side, height: 0), leave: CGSize(width: 24 * side, height: 0)))
        }
        Image(systemName: "chevron.down").font(.ui(.caption2, .medium)).foregroundStyle(Theme.tertiary)
      }
      .font(.ui(.footnote, .medium))
      .padding(.horizontal, 8)
      .frame(minHeight: Theme.reach)
      .hoverGround()
      .contentShape(.rect)
    }
    .menuStyle(.button)
    .buttonStyle(.plain)
    .menuIndicator(.hidden)
    .accessibilityLabel(title)
    .accessibilityValue(words)
  }
}

/// The languages used last, and then all.
private struct LanguageItems: View {
  let model: PanelModel
  let picked: String?
  let pick: (String) -> Void

  var body: some View {
    let recent = model.store.settings.mac.recentLanguages
    ForEach(recent, id: \.self) { item($0, Languages.englishName($0)) }
    if !recent.isEmpty { Divider() }
    ForEach(LanguageChoices.all.filter { !recent.contains($0.tag) }, id: \.tag) { item($0.tag, $0.name) }
  }

  private func item(_ tag: String, _ name: String) -> some View {
    Toggle(name, isOn: Binding(get: { tag == picked }, set: { _ in pick(tag) }))
  }
}
