import SwiftUI

extension EnvironmentValues {
  /// The corner of a button. A window with rounder corners gives its buttons rounder ones.
  @Entry var controlRadius = Theme.controlRadius
  #if os(macOS)
    /// The side of the mark in an ``IconButton``. A font does not change a drawing.
    @Entry var markSize: CGFloat = 16
  #endif
}

/// A full width button. `.primary` is the one main action of a screen or card.
struct PortatoButtonStyle: ButtonStyle {
  enum Kind { case primary, secondary, dangerFill, plain }
  var kind: Kind = .primary
  var isWide = true
  /// The desktop's press: smaller under the finger instead of lighter.
  var scales = false
  @Environment(\.isEnabled) private var isEnabled
  @Environment(\.controlRadius) private var radius
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .font(.ui(Self.type, .medium))
      .multilineTextAlignment(.center)
      .foregroundStyle(text)
      .padding(.horizontal, Self.padding.width)
      .padding(.vertical, Self.padding.height)
      .frame(maxWidth: isWide ? .infinity : nil, minHeight: Self.height)
      .hoverGround(hover, radius: radius)
      .background(fill, in: .rect(cornerRadius: radius, style: .continuous))
      .overlay {
        if kind == .secondary {
          RoundedRectangle(cornerRadius: radius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
        }
      }
      .contentShape(.rect(cornerRadius: radius, style: .continuous))
      .opacity(isEnabled || !isFilled ? 1 : Self.off)
      .scaleEffect(scales && !reduce && configuration.isPressed ? 0.97 : 1)
      .opacity(configuration.isPressed && (!scales || reduce) ? 0.75 : 1)
      .motion(scales ? Motion.press : Motion.snappy, value: configuration.isPressed)
  }

  #if os(macOS)
    private static let type = Font.TextStyle.callout
    private static let padding = CGSize(width: 14, height: 5)
    private static let height: CGFloat = 32
    /// A filled button that is off keeps its color, and only gets paler.
    private static let off = 0.4
  #else
    private static let type = Font.TextStyle.body
    private static let padding = CGSize(width: 16, height: 10)
    private static let height: CGFloat = 44
    private static let off = 1.0
  #endif

  private var isFilled: Bool { kind == .primary || kind == .dangerFill }
  /// The color of a button that is off, and not its opacity, says so.
  private var isGray: Bool { !isEnabled && (!isFilled || Self.off == 1) }

  private var hover: Color {
    switch kind {
    case .primary, .dangerFill: Theme.background.opacity(0.16)
    case .secondary, .plain: Theme.foreground.opacity(0.06)
    }
  }

  private var text: Color {
    if isGray { return Theme.tertiary }
    return switch kind {
    case .primary: Theme.background
    case .dangerFill: Theme.background
    case .secondary: Theme.foreground
    case .plain: Theme.secondary
    }
  }

  private var fill: Color {
    if isGray, isFilled { return Theme.border }
    return switch kind {
    case .primary: Theme.foreground
    case .dangerFill: Theme.danger
    case .secondary: Self.quiet(isEnabled)
    case .plain: .clear
    }
  }

  #if os(macOS)
    /// The ground of the window shows through, because a button can stand on a raised one.
    private static func quiet(_ isEnabled: Bool) -> Color { isEnabled ? .clear : Theme.foreground.opacity(0.03) }
  #else
    private static func quiet(_ isEnabled: Bool) -> Color { Theme.surface }
  #endif
}

#if os(macOS)
  extension PrimitiveButtonStyle where Self == RingedButtonStyle<PortatoButtonStyle> {
    static func portato(_ kind: PortatoButtonStyle.Kind = .primary, wide: Bool = true, scales: Bool = false) -> Self {
      Self(base: PortatoButtonStyle(kind: kind, isWide: wide, scales: scales))
    }
  }
#else
  extension ButtonStyle where Self == PortatoButtonStyle {
    static func portato(_ kind: PortatoButtonStyle.Kind = .primary, wide: Bool = true, scales: Bool = false)
      -> PortatoButtonStyle
    {
      PortatoButtonStyle(kind: kind, isWide: wide, scales: scales)
    }
  }
#endif

extension View {
  /// For a button that draws its own look.
  func plainButton() -> some View {
    #if os(macOS)
      buttonStyle(.plain).focusRing()
    #else
      buttonStyle(.plain)
    #endif
  }

  /// A tint behind the view while the pointer is over it. A phone has no pointer.
  func hoverGround(_ tint: Color = Theme.foreground.opacity(0.06), radius: CGFloat = 6) -> some View {
    #if os(macOS)
      modifier(HoverGround(tint: tint, radius: radius))
    #else
      self
    #endif
  }

  /// A card with a shape of its own gets a little darker in light mode and lighter in dark mode.
  fileprivate func hoverShade() -> some View {
    #if os(macOS)
      modifier(HoverShade())
    #else
      self
    #endif
  }
}

#if os(macOS)
  private struct HoverGround: ViewModifier {
    let tint: Color
    let radius: CGFloat
    @Environment(\.isEnabled) private var isEnabled
    @State private var isOver = false

    func body(content: Content) -> some View {
      content
        .background(isOver && isEnabled ? tint : .clear, in: .rect(cornerRadius: radius, style: .continuous))
        .contentShape(.rect)
        .onHover { isOver = $0 }
        .motion(Motion.instant, value: isOver)
    }
  }

  private struct HoverShade: ViewModifier {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.colorScheme) private var scheme
    @State private var isOver = false

    func body(content: Content) -> some View {
      content
        .brightness(isOver && isEnabled ? (scheme == .dark ? 0.04 : -0.03) : 0)
        .onHover { isOver = $0 }
        .motion(Motion.instant, value: isOver)
    }
  }
#endif

/// A row or an icon without a frame of its own: it only dims under the finger.
struct RowButtonStyle: ButtonStyle {
  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .hoverGround(radius: Theme.controlRadius)
      .opacity(configuration.isPressed ? 0.5 : 1)
      .motion(Motion.snappy, value: configuration.isPressed)
  }
}

#if os(macOS)
  extension PrimitiveButtonStyle where Self == RingedButtonStyle<RowButtonStyle> {
    static var row: Self { Self(base: RowButtonStyle()) }
  }
#else
  extension ButtonStyle where Self == RowButtonStyle {
    static var row: RowButtonStyle { RowButtonStyle() }
  }
#endif

/// A card or a row that gets smaller under the finger, as the desktop's choices do.
struct PressButtonStyle: ButtonStyle {
  @Environment(\.accessibilityReduceMotion) private var reduce

  func makeBody(configuration: Configuration) -> some View {
    configuration.label
      .hoverShade()
      .scaleEffect(!reduce && configuration.isPressed ? 0.97 : 1)
      .opacity(reduce && configuration.isPressed ? 0.6 : 1)
      .motion(Motion.press, value: configuration.isPressed)
  }
}

#if os(macOS)
  extension PrimitiveButtonStyle where Self == RingedButtonStyle<PressButtonStyle> {
    static var press: Self { Self(base: PressButtonStyle()) }
  }
#else
  extension ButtonStyle where Self == PressButtonStyle {
    static var press: PressButtonStyle { PressButtonStyle() }
  }
#endif

/// A mark alone, with a touch area around it.
struct IconButton: View {
  let name: String
  let icon: String
  var area = CGSize(width: Theme.reach, height: Theme.reach)
  let action: () -> Void
  #if os(macOS)
    @Environment(\.markSize) private var size
  #endif

  init(
    _ name: String, icon: String, area: CGSize = CGSize(width: Theme.reach, height: Theme.reach),
    action: @escaping () -> Void
  ) {
    (self.name, self.icon, self.area, self.action) = (name, icon, area, action)
  }

  var body: some View {
    Button(action: action) {
      mark.frame(width: area.width, height: area.height).contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(name)
  }

  #if os(macOS)
    private var mark: some View { MarkIcon(name: icon, size: size) }
  #else
    private var mark: some View { MarkIcon(name: icon) }
  #endif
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

  #if os(macOS)
    private static let edge = CGSize(width: 14, height: 10)
  #else
    private static let edge = CGSize(width: 12, height: 10)
  #endif

  var body: some View {
    if presses { button.buttonStyle(.press) } else { button.plainButton() }
  }

  private var button: some View {
    Button(action: pick) {
      HStack(alignment: .firstTextBaseline, spacing: 12) {
        mark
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
      .padding(.horizontal, Self.edge.width)
      .padding(.vertical, Self.edge.height)
      .frame(minHeight: Theme.reach)
      .hoverGround(Theme.foreground.opacity(0.04), radius: Theme.wellRadius)
      .contentShape(.rect)
    }
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  #if os(macOS)
    private var mark: some View { RadioMark(isPicked: isPicked) }
  #else
    private var mark: some View {
      Image(systemName: symbol)
        .iconColumn(22)
        .contentTransition(.symbolEffect(.replace))
        .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
    }

    private var symbol: String {
      isMulti ? (isPicked ? "checkmark.square.fill" : "square") : (isPicked ? "largecircle.fill.circle" : "circle")
    }
  #endif
}
