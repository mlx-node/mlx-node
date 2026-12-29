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
        [
          MenuGroup([
            MenuRow(id: "", title: "Detect it", isPicked: model.from == nil, also: "automatic") { model.pickFrom(nil) }
          ])
        ] + languages(picked: model.from) { model.pickFrom($0) }
      }
      Button {
        withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) {
          turns += 1
          model.swap()
        }
      } label: {
        LegatoIcon("arrow.left.arrow.right", size: 15)
          .foregroundStyle(model.canSwap ? Theme.secondary : Theme.tertiary)
          .rotationEffect(.degrees(reduce ? 0 : turns * 180))
          .frame(width: 30, height: 30)
      }
      .buttonStyle(.quiet())
      .disabled(!model.canSwap)
      .help("Swap the languages")
      .accessibilityLabel("Swap the languages")
      .accessibilityHint(source == nil ? "" : "The answer becomes the text")
      LanguageMenu(title: "Into", words: name(model.target), side: -1) {
        languages(picked: LanguageChoices.known(model.target)) { model.pickTo($0) }
      }
      Spacer(minLength: 0)
    }
    .environment(\.controlRadius, 10)
    .padding(.horizontal, 8)
    .padding(.bottom, 6)
  }

  private var from: String {
    if let from = model.from { return name(from) }
    return model.detected.map { "Detected \(name($0))" } ?? "Detect the language"
  }

  private func name(_ tag: String) -> String { Languages.englishName(LanguageChoices.known(tag) ?? tag) }

  /// The ones used last, and then all.
  private func languages(picked: String?, pick: @escaping (String) -> Void) -> [MenuGroup] {
    let recent = model.store.settings.mac.recentLanguages
    let row = { (tag: String, name: String) in
      MenuRow.language(tag, name, isPicked: tag == picked) { pick(tag) }
    }
    return [
      MenuGroup(recent.map { row($0, Languages.englishName($0)) }),
      MenuGroup(LanguageChoices.all.filter { !recent.contains($0.tag) }.map { row($0.tag, $0.name) }),
    ]
  }
}

private struct LanguageMenu: View {
  let title: String
  let words: String
  /// Where the other language is.
  let side: CGFloat
  let groups: () -> [MenuGroup]

  var body: some View {
    DeskMenu(title: title, value: words, search: "Find a language", groups: groups) { isOpen in
      HStack(spacing: 5) {
        ZStack(alignment: .leading) {
          Text(words)
            .id(words)
            .multilineTextAlignment(.leading)
            .transition(.slide(24 * side))
        }
        MenuChevron(isOpen: isOpen)
      }
      .font(.ui(.callout, .medium))
      .padding(.horizontal, 10)
      .frame(minHeight: 28)
    }
  }
}
