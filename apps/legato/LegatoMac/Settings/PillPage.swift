import LegatoKit
import SwiftUI

/// The pill as it stands beside a selection, and everything that changes it.
struct PillPage: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    let isOn = app.settings.mac.showsPill
    SettingsPageBody(intro: "Select text in an app that Legato may control, and the pill comes beside it.") {
      PillPreview()
      if isOn, app.desk.access.control == .none {
        HintCard(text: "Legato may control no app yet, so the pill stays away. Shortcuts work without it.") {
          PageLink(title: "Permissions", page: .permissions)
        }
      }
      RowGroup {
        SwitchRow(title: "Show the pill", isOn: $app.settings.mac.showsPill)
      }
      Group {
        RowGroup("Its places") {
          ForEach(0..<WritingSettings.mostInPill, id: \.self) { place in
            if place > 0 { RowLine() }
            PlaceRow(place: place)
          }
        } note: {
          Text("All other actions are behind the dots at its end. For a single word, Explain becomes Define.")
        }
        RowGroup("Its look") {
          SettingRow(title: "Comes") {
            Segments(
              title: "Comes", choices: [(0, "At once"), (0.5, "After 0.5 s"), (1, "After 1 s")],
              picked: $app.settings.mac.pillDelay)
          }
          RowLine()
          SettingRow(title: "Symbols") {
            Segments(
              title: "Symbols", choices: [(MacSettings.PillStyle.color, "Color"), (.plain, "One tone")],
              picked: $app.settings.mac.pillStyle)
          }
          RowLine()
          SettingRow(title: "Names") {
            Segments(
              title: "Names", choices: [(true, "With names"), (false, "Symbols only")],
              picked: $app.settings.mac.pillShowsNames)
          }
        }
      }
      .disabled(!isOn)
      .opacity(isOn ? 1 : 0.5)
    }
    .motion(Motion.fast, value: isOn)
  }
}

/// The ground of the pill and the panel on a page. Their own windows have glass there.
struct FloatingGround<Content: View>: View {
  let radius: CGFloat
  @ViewBuilder let content: Content

  var body: some View {
    let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
    content
      .background(Theme.surface, in: shape)
      .overlay { shape.strokeBorder(Theme.border).allowsHitTesting(false) }
      .compositingGroup()
      .shadow(color: .black.opacity(0.12), radius: 10, y: 4)
  }
}

extension AnyTransition {
  /// As its window does it: it rises when it comes, and only fades when it goes.
  static var pill: AnyTransition { AnyTransition(Travel(enter: CGSize(width: 0, height: 4), leave: .zero)) }
}

/// The action in one of the three places.
private struct PlaceRow: View {
  let place: Int
  @Environment(DeskModel.self) private var app

  private var id: WritingAction.ID? {
    let ids = app.settings.pillPlaces
    return ids.indices.contains(place) ? ids[place] : nil
  }

  var body: some View {
    let action = id.flatMap { id in app.settings.actions.first { $0.id == id } }
    let check = ActionChoice.check
    let title = ["First", "Second", "Third"][place]
    SettingRow(
      title: title, detail: action.map { $0.isOffered ? nil : "\($0.shownName) is off on the page Actions." } ?? nil
    ) {
      ChoiceMenu(
        title: title, value: id == check.id ? check.name : action?.shownName ?? "Empty",
        picked: Binding {
          id
        } set: {
          app.settings.setPill($0, at: place)
        }
      ) {
        ForEach(app.settings.actions.filter { $0.isOffered || $0.id == id }) { action in
          Label(action.shownName, systemImage: action.symbol).tag(WritingAction.ID?.some(action.id))
        }
        Label(check.name, systemImage: check.symbol).tag(WritingAction.ID?.some(check.id))
        Divider()
        Text("Empty").tag(WritingAction.ID?.none)
      }
    }
  }
}

/// The real pill under an invented text. A change of the settings changes it, and a click plays its way in again.
private struct PillPreview: View {
  @Environment(DeskModel.self) private var app
  @State private var isShown = false
  @State private var plays = 0

  var body: some View {
    let mac = app.settings.mac
    VStack(alignment: .leading, spacing: 8) {
      Text(Self.text).font(.ui(.body)).foregroundStyle(Theme.secondary)
      ZStack(alignment: .topLeading) {
        if isShown {
          FloatingGround(radius: PillView.radius) { PillView { _ in plays += 1 } }.transition(.pill)
        }
      }
      .frame(maxWidth: .infinity, minHeight: 44, alignment: .topLeading)
    }
    .padding(20)
    .frame(maxWidth: .infinity, alignment: .leading)
    .well(radius: Theme.cardRadius)
    .accessibilityElement(children: .contain)
    .accessibilityLabel("The pill, as it looks now")
    .task(id: Play(count: plays, delay: mac.pillDelay, isOn: mac.showsPill)) { await play(mac) }
  }

  private struct Play: Hashable {
    var count: Int
    var delay: Double
    var isOn: Bool
  }

  private func play(_ mac: MacSettings) async {
    withAnimation(Motion.exit) { isShown = false }
    guard mac.showsPill else { return }
    try? await Task.sleep(for: .seconds(0.3 + mac.pillDelay))
    if !Task.isCancelled { withAnimation(Motion.fast) { isShown = true } }
  }

  private static let text: AttributedString = {
    var picked = AttributedString("Bring a warm coat, because the wind is strong")
    picked.foregroundColor = Theme.foreground
    picked.backgroundColor = Theme.info.opacity(0.2)
    return picked + AttributedString(" on the upper deck.")
  }()
}
