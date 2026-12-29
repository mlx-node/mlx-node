import PortatoKit
import SwiftUI

/// Every animation of the app. With Reduce Motion each one becomes a short crossfade.
enum Motion {
  static let smooth = Animation.spring(duration: 0.4, bounce: 0)
  static let snappy = Animation.spring(duration: 0.26, bounce: 0.12)
  /// The desktop's `spring.snappy`: a press, a switch thumb, a picked choice.
  static let press = Animation.spring(duration: 0.26, bounce: 0)
  /// The way of a switch thumb from end to end.
  static let thumb = Animation.spring(duration: 0.3, bounce: 0)
  /// The desktop's `spring.morph`: an indicator that slides, a chart that reshapes.
  static let morph = Animation.spring(duration: morphTime, bounce: 0)
  static let morphTime = 0.42
  /// The desktop's `duration.instant` and `duration.fast`: a mark or a word that changes in place.
  static let instant = Animation.timingCurve(0.22, 1, 0.36, 1, duration: 0.12)
  static let fast = Animation.timingCurve(0.22, 1, 0.36, 1, duration: 0.16)
  /// What a person opens comes into focus.
  static let reveal = Animation.timingCurve(0.16, 1, 0.3, 1, duration: 0.24)
  /// The desktop's `duration.standard`: a color or a word that takes its time.
  static let standard = Animation.timingCurve(0.22, 1, 0.36, 1, duration: 0.24)
  /// The arc of a ring.
  static let sweep = Animation.timingCurve(0.22, 1, 0.36, 1, duration: 0.48)
  /// The first draw of a small line.
  static let trace = Animation.timingCurve(0.65, 0, 0.35, 1, duration: traceTime)
  static let traceTime = 0.48
  /// The map of a route: the dot that goes along a leg to the picked stop, and the ring around its place after it.
  static let trip = Animation.timingCurve(0.65, 0, 0.35, 1, duration: 0.6)
  static let ping = Animation.timingCurve(0.16, 1, 0.3, 1, duration: 0.9)
  /// An icon that draws itself.
  static let drawTime = 0.24
  static let drawCurve = UnitCurve.bezier(
    startControlPoint: UnitPoint(x: 0.65, y: 0), endControlPoint: UnitPoint(x: 0.35, y: 1))
  /// Between the parts that arrive together.
  static let stagger = 0.035
  /// The sidebar. The desktop's spring (0.576 s here) is too slow under a finger.
  static let glide = Animation.spring(duration: glidePeriod, bounce: 0)
  private static let glidePeriod = 0.36
  /// ``glide`` from a finger. `speed` is in ways to the end per second. A higher one than the limit goes past the end.
  static func glide(speed: CGFloat) -> Animation {
    .interpolatingSpring(
      duration: glidePeriod, bounce: 0, initialVelocity: min(max(0, speed), 2 * .pi / glidePeriod))
  }
  /// Code that moves from version to version, and how long Play rests on each one.
  static let code = UiCodeTiming(
    glide: 0.6, leave: 0.18, lift: 0.28, typing: 0.24, character: 0.012, shortest: 0.16, longest: 0.9, band: 0.16,
    caret: 0.2, back: 1.6)
  static let codeRest = 3.2
  static let exit = Animation.easeOut(duration: 0.18)
  static let reduced = Animation.easeOut(duration: 0.15)

  static func pick(_ animation: Animation, reduce: Bool) -> Animation { reduce ? reduced : animation }
}

private struct MotionModifier<V: Equatable>: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  let animation: Animation
  let value: V
  func body(content: Content) -> some View {
    content.animation(Motion.pick(animation, reduce: reduce), value: value)
  }
}

private struct TravelModifier: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  let phase: TransitionPhase
  let enter: CGSize
  let leave: CGSize
  func body(content: Content) -> some View {
    let offset = phase == .willAppear ? enter : phase == .didDisappear ? leave : .zero
    content.opacity(phase.isIdentity ? 1 : 0).offset(reduce ? .zero : offset)
  }
}

/// Moves by a fixed distance and fades; only fades with Reduce Motion.
struct Travel: Transition {
  var enter: CGSize
  var leave: CGSize
  func body(content: Content, phase: TransitionPhase) -> some View {
    content.modifier(TravelModifier(phase: phase, enter: enter, leave: leave))
  }
}

extension AnyTransition {
  /// The old one is gone before the new one comes.
  static var swap: AnyTransition {
    .asymmetric(
      insertion: .opacity.animation(.easeOut(duration: 0.2).delay(0.1)),
      removal: .opacity.animation(.easeOut(duration: 0.1)))
  }
  static var rise: AnyTransition { AnyTransition(Travel(enter: CGSize(width: 0, height: 8), leave: .zero)) }
  /// The next pairing stage comes from the right, and the old one leaves to the left.
  static var stage: AnyTransition {
    AnyTransition(Travel(enter: CGSize(width: 36, height: 0), leave: CGSize(width: -36, height: 0)))
  }
  #if os(macOS)
    /// A page in the place of another one, which is gone before this one comes. So no text stands over another.
    static func page(from way: CGSize = CGSize(width: 0, height: 6)) -> AnyTransition {
      .asymmetric(
        insertion: AnyTransition(Travel(enter: way, leave: .zero))
          .animation(Motion.reveal.speed(1.1).delay(0.09)),
        removal: .opacity.animation(.easeOut(duration: 0.08)))
    }
  #endif
  static var fromBottom: AnyTransition {
    AnyTransition(Travel(enter: CGSize(width: 0, height: 120), leave: CGSize(width: 0, height: 24)))
  }
}

private struct Shimmer: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  let isOn: Bool
  let low: Double

  func body(content: Content) -> some View {
    if isOn, !reduce {
      content.mask {
        GeometryReader { proxy in
          LinearGradient(
            stops: [
              .init(color: .black.opacity(low), location: 0.34), .init(color: .black, location: 0.5),
              .init(color: .black.opacity(low), location: 0.66),
            ], startPoint: .leading, endPoint: .trailing
          )
          .frame(width: proxy.size.width * 3)
          // Not one animation that repeats for ever: each return to the screen adds one, and their sum moves the mask
          // off the text.
          .phaseAnimator([false, true]) { mask, moved in
            mask.offset(x: moved ? 0 : -proxy.size.width * 2)
          } animation: { moved in
            moved ? .linear(duration: 1.6) : nil
          }
        }
      }
    } else {
      content
    }
  }
}

private struct Pulse: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  let isOn: Bool
  func body(content: Content) -> some View {
    if isOn, !reduce {
      content.phaseAnimator([1.0, 0.35]) { view, opacity in
        view.opacity(opacity)
      } animation: { _ in
        .easeInOut(duration: 0.8)
      }
    } else {
      content
    }
  }
}

/// One short side to side move each time `count` goes up.
private struct Shake: ViewModifier {
  @Environment(\.accessibilityReduceMotion) private var reduce
  let count: Int
  func body(content: Content) -> some View {
    let width = reduce ? 0.0 : 1
    content.keyframeAnimator(initialValue: 0.0, trigger: count) { view, x in
      view.offset(x: x * width)
    } keyframes: { _ in
      LinearKeyframe(-8, duration: 0.06)
      LinearKeyframe(8, duration: 0.09)
      LinearKeyframe(-5, duration: 0.08)
      LinearKeyframe(0, duration: 0.07)
    }
  }
}

extension View {
  func motion<V: Equatable>(_ animation: Animation, value: V) -> some View {
    modifier(MotionModifier(animation: animation, value: value))
  }
  func shimmer(_ isOn: Bool = true, low: Double = 0.4) -> some View { modifier(Shimmer(isOn: isOn, low: low)) }
  func pulse(_ isOn: Bool) -> some View { modifier(Pulse(isOn: isOn)) }
  func shake(_ count: Int) -> some View { modifier(Shake(count: count)) }
}
