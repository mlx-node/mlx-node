import LegatoDesk
import LegatoKit
import SwiftUI

/// The actions for a selection, beside each other.
struct PillView: View {
  static let radius: CGFloat = 12

  /// Nil: as the settings say, for a text with a sentence in it.
  var choices: [ActionChoice]?
  /// The app of the selection, for "Not in …".
  var source: SourceApp?
  var close: () -> Void = {}
  let pick: (ActionChoice) -> Void
  @State private var over: String?
  @Namespace private var space
  @Environment(DeskModel.self) private var app
  @Environment(\.accessibilityReduceMotion) private var reduce

  private static let more = "more"

  var body: some View {
    let settings = app.settings.mac
    let choices = choices ?? ActionChoice.pill(app.settings, for: "A sentence.")
    HStack(spacing: 2) {
      ForEach(choices) { choice in
        Button { pick(choice) } label: {
          PillItem(
            choice: choice, showsName: settings.pillShowsNames,
            tint: settings.pillStyle == .color ? choice.tone.color : Theme.secondary)
        }
        .buttonStyle(.press)
        .help(settings.pillShowsNames ? "" : choice.name)
        .accessibilityLabel(choice.name)
        .background { ground(choice.id) }
        .onHover { hover(choice.id, $0) }
      }
      PillMore(others: others(than: choices), source: source, pick: pick, close: close)
        .background { ground(Self.more) }
        .onHover { hover(Self.more, $0) }
    }
    .padding(4)
    .fixedSize()
  }

  /// One highlight for all items: it slides under the pointer.
  @ViewBuilder private func ground(_ id: String) -> some View {
    if over == id {
      RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Theme.picked)
        .matchedGeometryEffect(id: reduce ? id : "over", in: space)
        .transition(.opacity)
    }
  }

  private func hover(_ id: String, _ isOver: Bool) {
    withAnimation(Motion.pick(Motion.press, reduce: reduce)) {
      if isOver { over = id } else if over == id { over = nil }
    }
  }

  private func others(than choices: [ActionChoice]) -> [ActionChoice] {
    ActionChoice.all(app.settings).filter { choice in !choices.contains { $0.id == choice.id } }
  }
}

private struct PillItem: View {
  let choice: ActionChoice
  let showsName: Bool
  let tint: Color

  var body: some View {
    HStack(spacing: 6) {
      Image(systemName: choice.symbol).foregroundStyle(tint)
      if showsName { Text(choice.name) }
    }
    .font(.ui(.callout, .medium))
    .padding(.horizontal, showsName ? 9 : 0)
    .frame(minWidth: 32, minHeight: Theme.reach)
    .contentShape(.rect)
  }
}

/// All other actions, and the way out for this app.
private struct PillMore: View {
  let others: [ActionChoice]
  let source: SourceApp?
  let pick: (ActionChoice) -> Void
  let close: () -> Void
  @Environment(DeskModel.self) private var app

  var body: some View {
    Menu {
      ForEach(others) { choice in
        Button { pick(choice) } label: {
          Label { Text(choice.name) } icon: { Image(nsImage: .symbol(choice.symbol, choice.tone)) }
        }
      }
      if let source, !source.bundleId.isEmpty {
        Divider()
        Button("Not in \(source.name)") {
          app.settings.mac.exclude(ExcludedApp(id: source.bundleId, name: source.name))
          close()
        }
      }
      Divider()
      Button("Settings") {
        close()
        app.showSettings(.pill)
      }
    } label: {
      Image(systemName: "ellipsis").font(.ui(.callout, .medium)).foregroundStyle(Theme.secondary)
        .frame(width: 30, height: Theme.reach)
        .contentShape(.rect)
    }
    .menuStyle(.button)
    .buttonStyle(.plain)
    .menuIndicator(.hidden)
    .accessibilityLabel("More")
  }
}
