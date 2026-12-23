import SwiftUI

/// A full width button. `.primary` is the one main action of a screen or card.
struct PortatoButtonStyle: ButtonStyle {
  enum Kind { case primary, secondary, dangerFill, plain }
  var kind: Kind = .primary
  var isWide = true
  /// The desktop's press: smaller under the finger instead of lighter.
  var scales = false
  @Environment(\.isEnabled) private var isEnabled
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .font(.ui(.body, .medium))
      .multilineTextAlignment(.center)
      .foregroundStyle(text)
      .padding(.horizontal, 16)
      .padding(.vertical, 10)
      .frame(maxWidth: isWide ? .infinity : nil, minHeight: 44)
      .background(fill, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .overlay {
        if kind == .secondary {
          RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
        }
      }
      .contentShape(.rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .scaleEffect(scales && !reduce && configuration.isPressed ? 0.97 : 1)
      .opacity(configuration.isPressed && (!scales || reduce) ? 0.75 : 1)
      .motion(scales ? Motion.press : Motion.snappy, value: configuration.isPressed)
  }

  private var text: Color {
    guard isEnabled else { return Theme.tertiary }
    return switch kind {
    case .primary: Theme.background
    case .dangerFill: Theme.background
    case .secondary: Theme.foreground
    case .plain: Theme.secondary
    }
  }

  private var fill: Color {
    guard isEnabled || kind == .secondary || kind == .plain else { return Theme.border }
    return switch kind {
    case .primary: Theme.foreground
    case .dangerFill: Theme.danger
    case .secondary: Theme.surface
    case .plain: .clear
    }
  }
}

extension ButtonStyle where Self == PortatoButtonStyle {
  static func portato(_ kind: PortatoButtonStyle.Kind = .primary, wide: Bool = true, scales: Bool = false)
    -> PortatoButtonStyle
  {
    PortatoButtonStyle(kind: kind, isWide: wide, scales: scales)
  }
}

/// A row or an icon without a frame of its own: it only dims under the finger.
struct RowButtonStyle: ButtonStyle {
  func makeBody(configuration: Configuration) -> some View {
    configuration.label.opacity(configuration.isPressed ? 0.5 : 1).motion(Motion.snappy, value: configuration.isPressed)
  }
}

extension ButtonStyle where Self == RowButtonStyle {
  static var row: RowButtonStyle { RowButtonStyle() }
}

/// A card or a row that gets smaller under the finger, as the desktop's choices do.
struct PressButtonStyle: ButtonStyle {
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .scaleEffect(!reduce && configuration.isPressed ? 0.97 : 1)
      .opacity(reduce && configuration.isPressed ? 0.6 : 1)
      .motion(Motion.press, value: configuration.isPressed)
  }
}

extension ButtonStyle where Self == PressButtonStyle {
  static var press: PressButtonStyle { PressButtonStyle() }
}

/// A mark alone, with a touch area around it.
struct IconButton: View {
  let name: String
  let icon: String
  var area = CGSize(width: 44, height: 44)
  let action: () -> Void

  init(_ name: String, icon: String, area: CGSize = CGSize(width: 44, height: 44), action: @escaping () -> Void) {
    (self.name, self.icon, self.area, self.action) = (name, icon, area, action)
  }

  var body: some View {
    Button(action: action) {
      Image(systemName: icon).frame(width: area.width, height: area.height).contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(name)
  }
}

/// A button that shows a spinner while its action runs, and takes no second press in that time.
struct AsyncButton<Label: View>: View {
  let action: () async -> Void
  @ViewBuilder let label: Label
  @State private var isBusy = false

  init(action: @escaping () async -> Void, @ViewBuilder label: () -> Label) {
    self.action = action
    self.label = label()
  }

  var body: some View {
    Button {
      guard !isBusy else { return }
      isBusy = true
      Task {
        await action()
        isBusy = false
      }
    } label: {
      label
        .opacity(isBusy ? 0 : 1)
        .overlay { if isBusy { ProgressView().controlSize(.small) } }
    }
    .disabled(isBusy)
    .accessibilityValue(isBusy ? "In progress" : "")
  }
}

extension AsyncButton where Label == Text {
  init(_ title: String, action: @escaping () async -> Void) {
    self.init(action: action) { Text(title) }
  }
}

/// One choice of a group: a radio or a check mark, a title and a line under it.
struct ChoiceRow: View {
  let title: String
  var detail: String?
  var tag: String?
  var isMulti = false
  let isPicked: Bool
  /// It gets smaller under the finger.
  var presses = false
  let pick: () -> Void

  var body: some View {
    if presses { button.buttonStyle(.press) } else { button.buttonStyle(.plain) }
  }

  private var button: some View {
    Button(action: pick) {
      HStack(alignment: .firstTextBaseline, spacing: 12) {
        Image(systemName: symbol)
          .iconColumn(22)
          .contentTransition(.symbolEffect(.replace))
          .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
        VStack(alignment: .leading, spacing: 2) {
          TaggedTitle(title: title, tag: tag).foregroundStyle(Theme.foreground)
          if let detail, !detail.isEmpty {
            Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
        }
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .font(.ui(.subheadline))
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  private var symbol: String {
    isMulti ? (isPicked ? "checkmark.square.fill" : "square") : (isPicked ? "largecircle.fill.circle" : "circle")
  }
}
