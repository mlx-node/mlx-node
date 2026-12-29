import SwiftUI

/// A menu of Legato, and what opens it. The label gets whether the menu is open, and the ground under it stays while it
/// is.
struct DeskMenu<Label: View>: View {
  /// For VoiceOver.
  let title: String
  var value = ""
  /// The words in the empty search field, for a menu that can have many rows.
  var search: String?
  /// More rows are on their way, and this line under the ones that are there says so. Nil: all are there.
  var looking: String?
  var look = MenuLook.quiet
  let groups: () -> [MenuGroup]
  @ViewBuilder let label: (_ isOpen: Bool) -> Label
  @State private var anchor = MenuAnchor()
  @State private var center = MenuCenter.shared
  @Environment(\.isEnabled) private var isEnabled

  var body: some View {
    let isOpen = center.owner === anchor
    Button(action: open) { label(isOpen) }
      .modifier(TriggerLook(look: look, isOpen: isOpen, open: open))
      .overlay {
        MenuAnchorView(
          anchor: anchor, press: isEnabled ? .left : nil, isAtEnd: look.isAtEnd, most: look.most, open: open
        )
        .accessibilityHidden(true)
      }
      .accessibilityLabel(title)
      .accessibilityValue(value)
      .accessibilityHint("Opens a menu")
      .onChange(of: looking) { if looking == nil { center.add(groups(), to: anchor) } }
      .onDisappear { if center.owner === anchor { center.close() } }
  }

  private func open() {
    let isByKey = [.keyDown, .keyUp].contains(NSApp.currentEvent?.type)
    center.open(title, groups(), search: search, looking: looking, from: anchor, isByKey: isByKey)
  }
}

/// How the trigger of a menu looks.
enum MenuLook: Equatable {
  /// A ground only under the pointer.
  case quiet
  /// This part of a ``GlideArea``, which has the ground.
  case part(String)
  /// The field of a setting. Its place is the end of a row.
  case field
  /// The main button of a page.
  case main

  /// The menu ends where the trigger ends, and not begins where it begins.
  var isAtEnd: Bool { self == .field || self == .main }

  /// A long list of a setting scrolls, and does not cover the page.
  var most: CGFloat { self == .field ? 376 : .infinity }
}

private struct TriggerLook: ViewModifier {
  let look: MenuLook
  let isOpen: Bool
  let open: () -> Void

  func body(content: Content) -> some View {
    switch look {
    case .quiet: content.buttonStyle(.quiet(isOn: isOpen))
    case .part(let part): content.buttonStyle(.glide(part, squeeze: 1)).holdsGlide(part, while: isOpen)
    case .main: content.buttonStyle(.portato(wide: false))
    case .field:
      content.buttonStyle(.field(isOpen: isOpen))
        .onKeyPress(keys: [.upArrow, .downArrow]) { _ in
          open()
          return .handled
        }
    }
  }
}

/// A box with a hairline. Like ``QuietButtonStyle`` it never changes its size.
private struct FieldButtonStyle: ButtonStyle {
  let isOpen: Bool

  func makeBody(configuration: Configuration) -> some View {
    configuration.label.modifier(FieldGround(isOn: isOpen || configuration.isPressed))
  }
}

private struct FieldGround: ViewModifier {
  let isOn: Bool
  @State private var isOver = false
  @Environment(\.isEnabled) private var isEnabled

  func body(content: Content) -> some View {
    let shape = RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
    let isLit = isOn || isOver && isEnabled
    content
      .opacity(isEnabled ? 1 : 0.5)
      .background { shape.fill(isLit ? Theme.muted : Theme.surface) }
      .overlay { shape.strokeBorder(isLit ? Theme.borderStrong : Theme.border).allowsHitTesting(false) }
      .contentShape(shape)
      .onHover { isOver = $0 }
      .motion(Motion.instant, value: isLit)
  }
}

extension PrimitiveButtonStyle where Self == RingedButtonStyle<FieldButtonStyle> {
  fileprivate static func field(isOpen: Bool) -> Self { Self(base: FieldButtonStyle(isOpen: isOpen)) }
}

/// The arrow of a trigger. It turns while the menu is open.
struct MenuChevron: View {
  let isOpen: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    LegatoIcon("chevron.down", size: 13)
      .foregroundStyle(Theme.tertiary)
      .rotationEffect(.degrees(isOpen ? 180 : 0))
      .animation(reduce ? nil : Motion.press, value: isOpen)
  }
}

/// The field of a setting: the picked choice, and the menu with all of them.
struct SelectField: View {
  /// For VoiceOver. The row has the words for the eye.
  let title: String
  /// The name of the picked choice, or what the menu adds.
  let value: String
  var icon: String?
  var tone = Tone.neutral
  var search: String?
  var looking: String?
  let groups: () -> [MenuGroup]

  var body: some View {
    DeskMenu(title: title, value: value, search: search, looking: looking, look: .field, groups: groups) { isOpen in
      HStack(spacing: 8) {
        if let icon { LegatoIcon(icon).foregroundStyle(tone.color) }
        Text(value).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
        MenuChevron(isOpen: isOpen)
      }
      .padding(.leading, icon == nil ? 12 : 10)
      .padding(.trailing, 10)
      .padding(.vertical, 6)
      .frame(minWidth: 168, minHeight: 32)
    }
  }
}

extension View {
  /// The menu of a right click.
  func deskContextMenu(_ title: String, groups: @escaping () -> [MenuGroup]) -> some View {
    modifier(ContextMenu(title: title, groups: groups))
  }
}

private struct ContextMenu: ViewModifier {
  let title: String
  let groups: () -> [MenuGroup]
  @State private var anchor = MenuAnchor()
  @State private var center = MenuCenter.shared

  func body(content: Content) -> some View {
    content
      .overlay {
        MenuAnchorView(anchor: anchor, press: .right) {
          center.open(title, groups(), search: nil, from: anchor, isByKey: false)
        }
        .accessibilityHidden(true)
      }
      .onDisappear { if center.owner === anchor { center.close() } }
  }
}
