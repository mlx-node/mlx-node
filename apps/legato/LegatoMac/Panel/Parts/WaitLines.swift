import SwiftUI

/// Three lines where the first words will stand. When these come, the lines fill the box of the text and fade.
struct WaitLines: View {
  /// The height of a line of the text.
  let line: CGFloat
  @Environment(\.fillsText) private var fills

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      ForEach([1, 0.86, 0.58], id: \.self) { width in
        GeometryReader { proxy in
          RoundedRectangle(cornerRadius: 5, style: .continuous)
            .fill(
              LinearGradient(colors: [Theme.raisedBorder, Theme.raisedWell], startPoint: .leading, endPoint: .trailing))
            .frame(width: proxy.size.width * (fills ? 1 : width), height: fills ? line : 10)
            .frame(maxHeight: .infinity)
        }
        .frame(height: line)
      }
    }
    .shimmer(low: 0.6)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("The model writes")
  }
}

extension EnvironmentValues {
  @Entry fileprivate var fillsText = false
}

private struct FillText: Transition {
  func body(content: Content, phase: TransitionPhase) -> some View {
    content.environment(\.fillsText, phase == .didDisappear).opacity(phase.isIdentity ? 1 : 0)
  }
}

private struct FocusModifier: ViewModifier {
  let phase: TransitionPhase
  @Environment(\.accessibilityReduceMotion) private var reduce

  func body(content: Content) -> some View {
    content.blur(radius: phase == .willAppear && !reduce ? 2 : 0).opacity(phase.isIdentity ? 1 : 0)
  }
}

private struct Focus: Transition {
  func body(content: Content, phase: TransitionPhase) -> some View { content.modifier(FocusModifier(phase: phase)) }
}

extension AnyTransition {
  /// For the ``WaitLines`` when the text comes.
  static var fillText: AnyTransition { AnyTransition(FillText()) }
  /// The first words come into focus.
  static var focus: AnyTransition { .asymmetric(insertion: AnyTransition(Focus()), removal: .identity) }
}
