import AppKit
import LegatoKit
import SwiftUI

/// The action, the last texts, the pin and the close button.
struct PanelHeader: View {
  let model: PanelModel
  let close: () -> Void

  var body: some View {
    HStack(spacing: 2) {
      if model.page == .recent {
        Button { model.page = .work } label: {
          HStack(spacing: 6) {
            Image(systemName: "chevron.backward").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
            Text("Last texts").font(.ui(.body, .medium))
          }
          .padding(.horizontal, 8)
          .frame(minHeight: Theme.reach)
          .contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityHint("Goes back")
      } else {
        ActionMenu(model: model)
      }
      Spacer(minLength: 8)
      if model.page == .work, !model.recent.isEmpty {
        PanelIcon("Last texts", icon: "clock.arrow.circlepath") { model.page = .recent }
      }
      PanelIcon(
        model.isPinned ? "Unpin" : "Keep open", icon: model.isPinned ? "pin.fill" : "pin",
        tint: model.isPinned ? Theme.foreground : Theme.secondary
      ) { model.isPinned.toggle() }
      .accessibilityAddTraits(model.isPinned ? .isSelected : [])
      PanelIcon("Close", icon: "xmark", keys: "esc", act: close)
    }
    .motion(Motion.fast, value: model.page)
  }
}

/// All actions, with their keys.
private struct ActionMenu: View {
  let model: PanelModel
  @Environment(DeskModel.self) private var app

  var body: some View {
    if let choice = model.choice {
      Menu {
        ForEach(Array(model.choices.enumerated()), id: \.element.id) { place, item in
          let row = Toggle(isOn: Binding(get: { item.id == choice.id }, set: { _ in model.pick(item) })) {
            Label { Text(item.name) } icon: { Image(nsImage: .symbol(item.symbol, item.tone)) }
          }
          if place < 9 {
            row.keyboardShortcut(KeyEquivalent(Character("\(place + 1)")), modifiers: .command)
          } else {
            row
          }
        }
        Divider()
        Button("Change the actions") { app.showSettings(.actions) }
      } label: {
        HStack(spacing: 7) {
          Image(systemName: choice.symbol).foregroundStyle(choice.tone.color)
            .contentTransition(.symbolEffect(.replace))
          Text(choice.name).font(.ui(.body, .medium)).multilineTextAlignment(.leading)
          Image(systemName: "chevron.down").font(.ui(.caption2, .medium)).foregroundStyle(Theme.tertiary)
        }
        .font(.ui(.callout))
        .padding(.horizontal, 8)
        .frame(minHeight: Theme.reach)
        .hoverGround()
        .contentShape(.rect)
      }
      .menuStyle(.button)
      .buttonStyle(.plain)
      .menuIndicator(.hidden)
      .motion(Motion.fast, value: choice)
      .accessibilityLabel("Action")
      .accessibilityValue(choice.name)
    }
  }
}

extension NSImage {
  /// A symbol that keeps its color in a menu.
  static func symbol(_ name: String, _ tone: Tone) -> NSImage {
    let colors = NSImage.SymbolConfiguration(paletteColors: [NSColor(tone.color)])
    let image =
      NSImage(systemSymbolName: name, accessibilityDescription: nil)
      ?? NSImage(systemSymbolName: "sparkles", accessibilityDescription: nil)
    let colored = image?.withSymbolConfiguration(colors) ?? NSImage()
    colored.isTemplate = false
    return colored
  }
}
