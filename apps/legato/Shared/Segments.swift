#if os(macOS)
  import SwiftUI

  /// A few choices beside each other. The ground of the picked one slides to its place.
  struct Segments<Value: Hashable>: View {
    /// Between the track and its parts. Their corners are smaller by it.
    private static var room: CGFloat { 3 }

    let title: String
    let choices: [(value: Value, name: String)]
    @Binding var picked: Value
    @Namespace private var space
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
      let shape = RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous)
      HStack(spacing: 2) {
        ForEach(choices, id: \.value) { choice in
          let isPicked = choice.value == picked
          Button {
            withAnimation(Motion.pick(Motion.press, reduce: reduce)) { picked = choice.value }
          } label: {
            SegmentName(name: choice.name, isPicked: isPicked && isEnabled)
              .background {
                if isPicked { ground.matchedGeometryEffect(id: "picked", in: space) }
              }
              .contentShape(.rect)
          }
          .buttonStyle(.plain)
          .focusRing(radius: Theme.controlRadius - Self.room)
          .accessibilityAddTraits(isPicked ? .isSelected : [])
        }
      }
      .padding(Self.room)
      .background(Theme.muted, in: shape)
      .overlay { shape.strokeBorder(Theme.border).allowsHitTesting(false) }
      .accessibilityElement(children: .contain)
      .accessibilityLabel(title)
    }

    private var ground: some View {
      let shape = RoundedRectangle(cornerRadius: Theme.controlRadius - Self.room, style: .continuous)
      return shape.fill(Theme.surface).overlay { shape.strokeBorder(Theme.border) }
        .shadow(color: .black.opacity(isEnabled ? 0.05 : 0), radius: 1, y: 1)
    }
  }

  private struct SegmentName: View {
    let name: String
    let isPicked: Bool
    @State private var isOver = false
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
      Text(name)
        .font(.ui(.footnote, .medium))
        .foregroundStyle(isPicked || isOver && isEnabled ? Theme.foreground : Theme.secondary)
        .padding(.horizontal, 10)
        .frame(minHeight: 26)
        .onHover { isOver = $0 }
        .motion(Motion.instant, value: isOver)
    }
  }
#endif
