#if os(macOS)
  import SwiftUI

  /// A few choices beside each other. The ground of the picked one slides to its place.
  struct Segments<Value: Hashable>: View {
    let title: String
    let choices: [(value: Value, name: String)]
    @Binding var picked: Value
    @Namespace private var space
    @Environment(\.accessibilityReduceMotion) private var reduce
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
      HStack(spacing: 2) {
        ForEach(choices, id: \.value) { choice in
          let isPicked = choice.value == picked
          Button {
            withAnimation(Motion.pick(Motion.press, reduce: reduce)) { picked = choice.value }
          } label: {
            Text(choice.name)
              .font(.ui(.footnote, .medium))
              .foregroundStyle(isPicked && isEnabled ? Theme.foreground : Theme.secondary)
              .padding(.horizontal, 10)
              .frame(minHeight: 24)
              .background {
                if isPicked {
                  RoundedRectangle(cornerRadius: 6, style: .continuous).fill(Theme.surface)
                    .overlay { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.border) }
                    .matchedGeometryEffect(id: "picked", in: space)
                }
              }
              .contentShape(.rect)
          }
          .buttonStyle(.plain)
          .accessibilityAddTraits(isPicked ? .isSelected : [])
        }
      }
      .padding(2)
      .background(Theme.muted, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .accessibilityElement(children: .contain)
      .accessibilityLabel(title)
    }
  }
#endif
