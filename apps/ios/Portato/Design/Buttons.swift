import SwiftUI

/// A full width button. `.primary` is the one main action of a screen or card.
struct PortatoButtonStyle: ButtonStyle {
  enum Kind { case primary, secondary, danger, dangerFill, plain }
  var kind: Kind = .primary
  var isWide = true
  @Environment(\.isEnabled) private var isEnabled

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .font(.body.weight(.medium))
      .multilineTextAlignment(.center)
      .foregroundStyle(text)
      .padding(.horizontal, 16)
      .padding(.vertical, 10)
      .frame(maxWidth: isWide ? .infinity : nil, minHeight: 44)
      .background(fill, in: .rect(cornerRadius: 14, style: .continuous))
      .overlay {
        if kind == .secondary || kind == .danger {
          RoundedRectangle(cornerRadius: 14, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
        }
      }
      .contentShape(.rect(cornerRadius: 14, style: .continuous))
      .opacity(configuration.isPressed ? 0.75 : 1)
      .motion(Motion.snappy, value: configuration.isPressed)
  }

  private var text: Color {
    guard isEnabled else { return Theme.tertiary }
    return switch kind {
    case .primary: Theme.background
    case .dangerFill: Theme.background
    case .secondary: Theme.foreground
    case .danger: Theme.danger
    case .plain: Theme.secondary
    }
  }

  private var fill: Color {
    guard isEnabled || kind == .secondary || kind == .danger || kind == .plain else { return Theme.border }
    return switch kind {
    case .primary: Theme.foreground
    case .dangerFill: Theme.danger
    case .secondary, .danger: Theme.surface
    case .plain: .clear
    }
  }
}

extension ButtonStyle where Self == PortatoButtonStyle {
  static func portato(_ kind: PortatoButtonStyle.Kind = .primary, wide: Bool = true) -> PortatoButtonStyle {
    PortatoButtonStyle(kind: kind, isWide: wide)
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
  let pick: () -> Void

  var body: some View {
    Button(action: pick) {
      HStack(alignment: .firstTextBaseline, spacing: 12) {
        Image(systemName: symbol)
          .iconColumn(22)
          .contentTransition(.symbolEffect(.replace))
          .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
        VStack(alignment: .leading, spacing: 2) {
          TaggedTitle(title: title, tag: tag).foregroundStyle(Theme.foreground)
          if let detail, !detail.isEmpty {
            Text(detail).font(.footnote).foregroundStyle(Theme.secondary)
          }
        }
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .font(.subheadline)
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  private var symbol: String {
    isMulti ? (isPicked ? "checkmark.square.fill" : "square") : (isPicked ? "largecircle.fill.circle" : "circle")
  }
}
