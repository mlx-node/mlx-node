import SwiftUI

/// The mark as a sign of what the assistant does.
struct AssistantMark: View {
  enum Phase: Equatable {
    case quiet
    case working
    /// `isPart`: the device found these by itself, because the model gave no answer.
    case found(Int, isPart: Bool = false)
    /// The text was checked and is right. The owner of the view goes back to ``quiet`` after a moment.
    case clean
    case trouble
  }

  let phase: Phase
  var side: CGFloat = 24
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ZStack {
      Notes().fill()
      slur
    }
    .foregroundStyle(phase == .clean ? Theme.success : Theme.foreground)
    .frame(width: side, height: side)
    // It starts beside the right eye and grows to the side.
    .overlay(alignment: .topLeading) { badge.offset(x: side * 0.86, y: -side * 0.26) }
    .motion(Motion.snappy, value: phase)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(words)
  }

  @ViewBuilder private var slur: some View {
    let line = StrokeStyle(lineWidth: side / 22, lineCap: .round, lineJoin: .round)
    if phase == .working, !reduce {
      // The slur is drawn from note to note, again and again.
      ZStack {
        Slur().fill().opacity(0.2)
        PhaseAnimator([0.0, 1.0]) { drawn in
          Slur().fill()
            .overlay { Slur().stroke(style: line) }
            .mask(alignment: .leading) { Rectangle().frame(width: side * drawn) }
        } animation: { drawn in
          drawn == 0 ? nil : .timingCurve(0.65, 0, 0.35, 1, duration: 0.9)
        }
      }
    } else {
      Slur().fill()
      Slur().stroke(style: line)
    }
  }

  @ViewBuilder private var badge: some View {
    switch phase {
    case .found(let count, let isPart):
      Text(count > 9 ? "9+" : "\(count)")
        .font(.system(size: side * 0.42, weight: .semibold)).monospacedDigit()
        .contentTransition(.numericText(value: Double(count)))
        .foregroundStyle(Theme.background)
        .padding(.horizontal, side * 0.14)
        .frame(minWidth: side * 0.62, minHeight: side * 0.62)
        .background(isPart ? Theme.warning : Theme.danger, in: .capsule)
        .transition(.scale(scale: 0.6).combined(with: .opacity))
    case .trouble:
      Circle().fill(Theme.warning).frame(width: side * 0.34, height: side * 0.34)
        .transition(.scale(scale: 0.6).combined(with: .opacity))
    case .quiet, .working, .clean: EmptyView()
    }
  }

  private var words: String {
    switch phase {
    case .quiet: "Assistant"
    case .working: "Assistant, checking"
    case .found(let count, let isPart):
      "Assistant, \(count) \(count == 1 ? "suggestion" : "suggestions")\(isPart ? ", needs attention" : "")"
    case .clean: "Assistant, no mistakes found"
    case .trouble: "Assistant, needs attention"
    }
  }
}
