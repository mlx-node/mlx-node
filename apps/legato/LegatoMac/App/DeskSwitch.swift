import SwiftUI

/// The switch of the desktop app: the label at the start of the line, and the switch at its end.
struct DeskSwitch: ToggleStyle {
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    let isOn = configuration.isOn
    Button { configuration.isOn.toggle() } label: {
      HStack(spacing: 12) {
        configuration.label.multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
        ZStack(alignment: isOn ? .trailing : .leading) {
          Capsule().fill(Theme.controlTrack)
          Capsule().fill(Theme.controlOn).opacity(isOn ? 1 : 0)
          Circle().fill(isOn ? Theme.controlThumbOn : Theme.controlThumb)
            .shadow(color: .black.opacity(0.16), radius: 1, y: 0.5)
            .frame(width: 14, height: 14)
            .padding(2)
        }
        .frame(width: 32, height: 18)
        .animation(Motion.pick(Motion.thumb, reduce: reduce), value: isOn)
      }
      .frame(minHeight: Theme.reach)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label } }
  }
}

extension ToggleStyle where Self == DeskSwitch {
  static var desk: DeskSwitch { DeskSwitch() }
}
