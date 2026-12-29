import LegatoKit
import SwiftUI

/// The action, the last texts, the pin and the close button.
struct PanelHeader: View {
  let model: PanelModel
  let entrance: PanelEntrance
  let close: () -> Void

  var body: some View {
    HStack(spacing: 0) {
      ZStack(alignment: .leading) {
        if model.page == .recent {
          Button { model.page = .work } label: {
            HStack(spacing: 8) {
              LegatoIcon("chevron.backward").foregroundStyle(Theme.secondary)
              Text("Last texts").font(.ui(.body, .medium))
            }
            .padding(.horizontal, 10)
            .frame(minHeight: 32)
          }
          .buttonStyle(.quiet())
          .accessibilityHint("Goes back")
          .transition(.swap)
        } else {
          ActionMenu(model: model, entrance: entrance).transition(.swap)
        }
      }
      Spacer(minLength: 8)
      GlideArea(radius: 10) {
        HStack(spacing: 0) {
          if model.page == .work, !model.recent.isEmpty {
            PanelIcon("Last texts", icon: "clock.arrow.circlepath") { model.page = .recent }.transition(.opacity)
          }
          PinIcon(model: model)
          PanelIcon("Close", icon: "xmark", keys: "esc", act: close)
        }
      }
      .opacity(entrance.shown)
    }
    .padding(.horizontal, 8)
    .padding(.top, 8)
    .padding(.bottom, 2)
  }
}

/// The pin keeps its line, and only its solid part comes and goes.
private struct PinIcon: View {
  let model: PanelModel

  var body: some View {
    let isOn = model.isPinned
    PanelIcon(
      isOn ? "Unpin" : "Keep open", icon: "pin", part: "pin", tint: isOn ? Theme.foreground : Theme.secondary
    ) {
      model.isPinned.toggle()
    } over: {
      LegatoIcon("pin.fill").scaleEffect(isOn ? 1 : 0.6).opacity(isOn ? 1 : 0)
    }
    .motion(Motion.snappy, value: isOn)
    .accessibilityAddTraits(isOn ? .isSelected : [])
  }
}

/// All actions, with their keys.
private struct ActionMenu: View {
  let model: PanelModel
  let entrance: PanelEntrance
  @Environment(DeskModel.self) private var app

  var body: some View {
    if let choice = model.choice {
      DeskMenu(title: "Action", value: choice.name, groups: { groups(choice) }) { isOpen in
        HStack(spacing: 8) {
          HeadLabel(choice: choice, entrance: entrance)
          MenuChevron(isOpen: isOpen).opacity(entrance.shown)
        }
        .modifier(PillWay(choice: choice, entrance: entrance))
        .padding(.horizontal, 10)
        .frame(minHeight: 32)
        .motion(Motion.morph, value: choice.id)
      }
    }
  }

  /// First what the person put into the pill, and Check.
  private func groups(_ picked: ActionChoice) -> [MenuGroup] {
    let rows = model.choices.enumerated().map { place, choice in
      MenuRow(
        id: choice.id, title: choice.name, icon: choice.symbol, tone: choice.tone,
        keys: place < 9 ? "⌘\(place + 1)" : nil, isPicked: choice.id == picked.id
      ) { model.pick(choice) }
    }
    let first = (model.choices.firstIndex(of: .check) ?? 0) + 1
    return [
      MenuGroup(Array(rows.prefix(first))), MenuGroup(Array(rows.dropFirst(first))),
      MenuGroup([
        MenuRow(id: "settings", title: "Change the actions", icon: "slider.horizontal.3") { app.showSettings(.actions) }
      ]),
    ]
  }
}
