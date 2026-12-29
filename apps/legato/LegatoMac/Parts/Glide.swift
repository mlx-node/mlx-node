import SwiftUI

/// Which part of a group has the one highlight.
@Observable
final class Glide {
  /// The last one stays known, so the highlight fades out where it was.
  private(set) var place: AnyHashable?
  private(set) var isOn = false
  var isPressed = false
  /// Where the parts are in their group.
  fileprivate(set) var frames: [AnyHashable: CGRect] = [:]
  /// The part of an open menu keeps the highlight while the pointer is away.
  @ObservationIgnored private var held: AnyHashable?
  @ObservationIgnored private var isAway = true

  /// From one part to the next one it moves. When it comes, it stands there at once.
  func go(to id: AnyHashable, moves: Bool) {
    isAway = false
    guard place != id || !isOn else { return }
    if isOn, moves { withAnimation(Motion.press) { place = id } } else { place = id }
    isOn = true
  }

  func leave() {
    if let held { go(to: held, moves: true) } else { isOn = false }
    (isAway, isPressed) = (true, false)
  }

  fileprivate func hold(_ id: AnyHashable?) {
    held = id
    if isAway { leave() }
  }

  /// A part goes away, also from under the pointer.
  fileprivate func forget(_ id: AnyHashable) {
    frames[id] = nil
    if place == id { (isOn, isPressed) = (false, false) }
  }
}

extension EnvironmentValues {
  /// The group around a part.
  @Entry fileprivate var glideGroup: GlideGroup?
}

private struct GlideGroup {
  let glide: Glide
  let space: Namespace.ID
  /// The pointer decides. In a menu also the keys do, so the menu does it.
  let followsPointer: Bool
}

/// Buttons near each other with one highlight, which glides under the pointer from one to the next.
struct GlideArea<Content: View>: View {
  let radius: CGFloat
  /// Nil: the pointer alone moves it.
  var glide: Glide?
  @ViewBuilder let content: Content
  @State private var own = Glide()
  @Namespace private var space

  var body: some View {
    let glide = glide ?? own
    content
      .environment(\.glideGroup, GlideGroup(glide: glide, space: space, followsPointer: self.glide == nil))
      .background { GlideGround(glide: glide, radius: radius) }
      .coordinateSpace(.named(space))
      .onHover { if !$0, self.glide == nil { glide.leave() } }
  }
}

private struct GlideGround: View {
  let glide: Glide
  let radius: CGFloat
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let frame = glide.place.flatMap { glide.frames[$0] } ?? .zero
    RoundedRectangle(cornerRadius: radius, style: .continuous)
      .fill(glide.isPressed ? Theme.pressed : Theme.hover)
      .frame(width: frame.width, height: frame.height)
      .position(x: frame.midX, y: frame.midY)
      .transaction { if reduce { $0.animation = nil } }
      .animation(Motion.instant) { $0.opacity(glide.isOn && frame != .zero ? 1 : 0) }
      .allowsHitTesting(false)
      .accessibilityHidden(true)
  }
}

extension View {
  /// A part of a ``GlideArea``.
  func glides(_ id: some Hashable) -> some View { modifier(GlidePart(id: AnyHashable(id))) }

  /// While `isOpen`, the highlight of the group comes back to this part.
  func holdsGlide(_ id: some Hashable, while isOpen: Bool) -> some View {
    modifier(GlideHold(id: AnyHashable(id), isOpen: isOpen))
  }
}

private struct GlideHold: ViewModifier {
  let id: AnyHashable
  let isOpen: Bool
  @Environment(\.glideGroup) private var group

  func body(content: Content) -> some View { content.onChange(of: isOpen) { group?.glide.hold(isOpen ? id : nil) } }
}

private struct GlidePart: ViewModifier {
  let id: AnyHashable
  @Environment(\.glideGroup) private var group
  @Environment(\.isEnabled) private var isEnabled

  func body(content: Content) -> some View {
    if let group {
      content
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(group.space)) } action: {
          group.glide.frames[id] = $0
        }
        .onDisappear { group.glide.forget(id) }
        .onHover { if $0, isEnabled, group.followsPointer { group.glide.go(to: id, moves: true) } }
    } else {
      content
    }
  }
}

/// A button of a ``GlideArea``: a press darkens the highlight and squeezes what is in the button. The button itself
/// stays where it is.
struct GlideButtonStyle: PrimitiveButtonStyle {
  let id: AnyHashable
  let radius: CGFloat
  let squeeze: CGFloat

  func makeBody(configuration: Configuration) -> some View {
    Button(configuration).buttonStyle(Press(squeeze: squeeze)).glides(id).focusRing(radius: radius)
  }

  private struct Press: ButtonStyle {
    let squeeze: CGFloat
    @Environment(\.glideGroup) private var group
    @Environment(\.accessibilityReduceMotion) private var reduce

    func makeBody(configuration: Configuration) -> some View {
      configuration.label
        .scaleEffect(configuration.isPressed && !reduce ? squeeze : 1)
        .motion(Motion.press, value: configuration.isPressed)
        .contentShape(.rect)
        .onChange(of: configuration.isPressed) { group?.glide.isPressed = configuration.isPressed }
    }
  }
}

extension PrimitiveButtonStyle where Self == GlideButtonStyle {
  static func glide(_ id: some Hashable, radius: CGFloat = 10, squeeze: CGFloat = 0.94) -> Self {
    GlideButtonStyle(id: AnyHashable(id), radius: radius, squeeze: squeeze)
  }
}
