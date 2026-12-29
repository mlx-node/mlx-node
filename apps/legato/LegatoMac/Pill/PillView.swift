import LegatoDesk
import LegatoKit
import SwiftUI

/// The actions for a selection, beside each other.
struct PillView: View {
  static let radius: CGFloat = 14

  /// Nil: as the settings say, for a text with a sentence in it.
  var choices: [ActionChoice]?
  /// The app of the selection, for "Not in …".
  var source: SourceApp?
  /// It went to the head of the panel already, so its place is empty.
  var gone: ActionChoice.ID?
  var places = PillPlaces()
  var close: () -> Void = {}
  let pick: (ActionChoice) -> Void
  @Environment(DeskModel.self) private var app

  var body: some View {
    let settings = app.settings.mac
    let choices = choices ?? ActionChoice.pill(app.settings, for: "A sentence.")
    GlideArea(radius: Self.radius - 4) {
      HStack(spacing: 2) {
        ForEach(choices) { choice in
          Button { pick(choice) } label: {
            PillLabel(
              choice: choice, showsName: settings.pillShowsNames,
              tint: settings.pillStyle == .color ? choice.tone.color : Theme.secondary
            )
            .opacity(choice.id == gone ? 0 : 1)
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { places.frames[choice.id] = $0 }
            .padding(.horizontal, settings.pillShowsNames ? 10 : 0)
            .frame(minWidth: 34, minHeight: 30)
          }
          .buttonStyle(.glide(choice.id, squeeze: 0.97))
          .help(settings.pillShowsNames ? "" : choice.name)
          .accessibilityLabel(choice.name)
        }
        Theme.raisedBorder.frame(width: 1, height: 16).padding(.horizontal, 3).accessibilityHidden(true)
        DeskMenu(title: "More", look: .part("more"), groups: { more(than: choices) }) { _ in
          LegatoIcon("ellipsis").foregroundStyle(Theme.secondary).frame(width: 30, height: 30)
        }
      }
      .padding(4)
    }
    .fixedSize()
  }

  /// All other actions, and the way out for this app.
  private func more(than choices: [ActionChoice]) -> [MenuGroup] {
    var last = [
      MenuRow(id: "settings", title: "Settings", icon: "gearshape") {
        close()
        app.showSettings(.pill)
      }
    ]
    if let source, !source.bundleId.isEmpty {
      last.insert(
        MenuRow(id: "exclude", title: "Not in \(source.name)", icon: "eye.slash") {
          app.settings.mac.exclude(ExcludedApp(id: source.bundleId, name: source.name))
          close()
        }, at: 0)
    }
    let others = ActionChoice.all(app.settings).filter { choice in !choices.contains { $0.id == choice.id } }
    return [
      MenuGroup(others.map { choice in
        MenuRow(id: choice.id, title: choice.name, icon: choice.symbol, tone: choice.tone) { pick(choice) }
      }),
      MenuGroup(last),
    ]
  }
}

/// Where the icons and the names stand in the pill, from its top. One of them goes from there into the panel.
final class PillPlaces {
  var frames: [ActionChoice.ID: CGRect] = [:]
}

/// The icon and the name of an action in the pill.
private struct PillLabel: View {
  let choice: ActionChoice
  let showsName: Bool
  let tint: Color

  var body: some View {
    HStack(spacing: 7) {
      LegatoIcon(choice.symbol).foregroundStyle(tint)
      if showsName { Text(choice.name) }
    }
    .font(.ui(.callout, .medium))
  }
}
