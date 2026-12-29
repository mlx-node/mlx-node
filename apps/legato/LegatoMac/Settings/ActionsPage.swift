import LegatoKit
import SwiftUI

/// The actions of the person, in the order that every menu has. One of them can be open to change it.
struct ActionsPage: View {
  @Environment(ActionDraft.self) private var draft

  var body: some View {
    if draft.action == nil { ActionList().transition(.page()) } else { ActionEditor().transition(.page()) }
  }
}

private struct ActionList: View {
  @Environment(DeskModel.self) private var app
  @Environment(ActionDraft.self) private var draft
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var drag: Drag?
  /// The way of a dropped row to its place.
  @State private var rest: Drag?
  @State private var heights: [WritingAction.ID: Double] = [:]

  private struct Drag: Equatable {
    var id: WritingAction.ID
    var distance: Double
  }

  var body: some View {
    let actions = app.settings.actions
    SettingsPageBody(intro: "The panel has the actions of the pill first, then Check, then the others in this order.")
    {
      VStack(spacing: 0) {
        ForEach(actions) { action in
          let shift = shift(of: action.id, in: actions)
          ActionRow(
            action: action, isFirst: action.id == actions.first?.id, isLifted: drag?.id == action.id,
            place: (actions.firstIndex { $0.id == action.id } ?? 0) + 1, count: actions.count,
            open: { draft.open(action) }, move: { move(action.id, by: $0) },
            drag: { drag(action.id, by: $0) }, drop: { drop(action.id) }
          )
          .onGeometryChange(for: Double.self) {
            $0.size.height
          } action: {
            heights[action.id] = $0
          }
          .offset(y: drag?.id == action.id ? drag?.distance ?? 0 : rest?.id == action.id ? rest?.distance ?? 0 : shift)
          .animation(Motion.pick(Motion.press, reduce: reduce), value: shift)
          .zIndex(drag?.id == action.id ? 2 : rest?.id == action.id ? 1 : 0)
        }
      }
      .card()
    }
  }

  // MARK: Order

  /// The rows between the old and the new place of the dragged one make room for it.
  private func shift(of id: WritingAction.ID, in actions: [WritingAction]) -> Double {
    guard let drag, drag.id != id, let start = actions.firstIndex(where: { $0.id == drag.id }),
      let own = actions.firstIndex(where: { $0.id == id })
    else { return 0 }
    let place = landing(from: start, by: drag.distance, heights: actions.map { heights[$0.id] ?? 0 }).place
    let height = heights[drag.id] ?? 0
    if own > start, own <= place { return -height }
    return own < start && own >= place ? height : 0
  }

  private func drag(_ id: WritingAction.ID, by distance: Double) {
    let actions = app.settings.actions
    guard let start = actions.firstIndex(where: { $0.id == id }) else { return }
    // Not past the ends of the list.
    let sizes = actions.map { heights[$0.id] ?? 0 }
    let (over, under) = (sizes[..<start].reduce(0, +), sizes[(start + 1)...].reduce(0, +))
    drag = Drag(id: id, distance: min(max(distance, -over), under))
  }

  private func drop(_ id: WritingAction.ID) {
    let actions = app.settings.actions
    guard let drag, let start = actions.firstIndex(where: { $0.id == id }) else { return self.drag = nil }
    let end = landing(from: start, by: drag.distance, heights: actions.map { heights[$0.id] ?? 0 })
    // The new order looks like the end of the drag, so nothing may move but the row itself.
    var still = Transaction()
    still.disablesAnimations = true
    withTransaction(still) {
      app.settings.move(id, to: end.place)
      self.drag = nil
      rest = Drag(id: id, distance: drag.distance - end.passed)
    }
    withAnimation(Motion.pick(Motion.press, reduce: reduce)) { rest = nil }
  }

  private func move(_ id: WritingAction.ID, by steps: Int) {
    guard let start = app.settings.actions.firstIndex(where: { $0.id == id }) else { return }
    withAnimation(Motion.pick(Motion.press, reduce: reduce)) { app.settings.move(id, to: start + steps) }
  }
}

private struct ActionRow: View {
  let action: WritingAction
  let isFirst: Bool
  let isLifted: Bool
  let place: Int
  let count: Int
  let open: () -> Void
  let move: (Int) -> Void
  let drag: (Double) -> Void
  let drop: () -> Void
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    let isOn = action.isOn
    HStack(spacing: 0) {
      LegatoIcon("line.3.horizontal", size: 14)
        .foregroundStyle(Theme.tertiary)
        .frame(width: 36, height: 40)
        .contentShape(.rect)
        .focusable(interactions: .activate)
        .focusRing()
        .onKeyPress(keys: [.upArrow, .downArrow]) { press in
          move(press.key == .upArrow ? -1 : 1)
          return .handled
        }
        // Of the whole window: the row moves under the pointer.
        .gesture(
          DragGesture(minimumDistance: 2, coordinateSpace: .global)
            .onChanged { drag($0.translation.height) }
            .onEnded { _ in drop() }
        )
        .accessibilityLabel("Place of \(action.shownName)")
        .accessibilityValue("\(place) of \(count)")
        .accessibilityAdjustableAction { move($0 == .increment ? -1 : 1) }
      Button(action: open) {
        HStack(spacing: 10) {
          LegatoIcon(action.symbol, size: 17).foregroundStyle(action.tone.color)
          Text(action.shownName)
          if app.settings.pillPlaces.contains(action.id) { Badge { Text("In the pill") } }
          Spacer(minLength: 0)
          LegatoIcon("chevron.forward", size: 14).foregroundStyle(Theme.tertiary)
        }
        .multilineTextAlignment(.leading)
        .opacity(isOn ? 1 : 0.5)
        .frame(minHeight: 40)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityHint("Opens it to change it")
      .accessibilityAction(named: "Move up") { move(-1) }
      .accessibilityAction(named: "Move down") { move(1) }
      Toggle("Show \(action.shownName)", isOn: $app.settings.actions[id: action.id].isOn)
        .labelsHidden().toggleStyle(.bareDesk)
        .padding(.leading, 12)
        .padding(.trailing, 14)
    }
    .background(isLifted ? Theme.muted : Theme.surface)
    .overlay(alignment: .top) { if !isFirst { RowLine() } }
    .deskContextMenu(action.shownName) {
      [
        MenuGroup([MenuRow(id: "change", title: "Change", icon: "pencil", pick: open)]),
        MenuGroup([
          MenuRow(id: "up", title: "Move up", icon: "arrow.up", isOn: place > 1) { move(-1) },
          MenuRow(id: "down", title: "Move down", icon: "arrow.down", isOn: place < count) { move(1) },
        ]),
      ]
    }
    .motion(Motion.fast, value: isOn)
    .motion(Motion.fast, value: isLifted)
  }
}

/// The switch of the desktop app without its words, for a row that has more in it than a title.
private struct BareSwitch: ToggleStyle {
  func makeBody(configuration: Configuration) -> some View {
    Toggle(isOn: configuration.$isOn) { EmptyView() }.toggleStyle(.desk).fixedSize()
      .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label } }
  }
}

extension ToggleStyle where Self == BareSwitch {
  fileprivate static var bareDesk: BareSwitch { BareSwitch() }
}
