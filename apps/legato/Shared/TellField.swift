import SwiftUI

/// Free words for the model, such as "make it rhyme".
struct TellField: View {
  @Binding var text: String
  var prompt = "Tell it what to do"
  let send: () -> Void

  private var isEmpty: Bool { text.allSatisfy(\.isWhitespace) }

  #if os(macOS)
    private static let button: CGFloat = 24
    private static let edge: CGFloat = 6
  #else
    private static let button: CGFloat = 32
    private static let edge: CGFloat = 12
  #endif

  var body: some View {
    HStack(alignment: .bottom, spacing: 4) {
      TextField(prompt, text: $text, axis: .vertical)
        .lineLimit(1...4)
        .font(.ui(.body))
        #if os(macOS)
          .textFieldStyle(.plain)
          // Return ends the editing on a Mac, and never comes as a new line.
          .onSubmit { if !isEmpty { send() } }
        #endif
        .submitLabel(.send)
        .onChange(of: text) { old, new in
          guard new.contains(where: \.isNewline) else { return }
          // Return sends, on the screen and on a hardware keyboard. A pasted text becomes one line.
          let isReturn = new.count == old.count + 1
          text = isReturn ? old : new.split(whereSeparator: \.isNewline).joined(separator: " ")
          if isReturn, !isEmpty { send() }
        }
        .padding(.vertical, Self.edge)
      Button(action: send) {
        Image(systemName: "arrow.up").font(.ui(.subheadline, .bold))
          .foregroundStyle(isEmpty ? Theme.tertiary : Theme.background)
          .frame(width: Self.button, height: Self.button)
          .background(isEmpty ? Theme.border : Theme.foreground, in: .circle)
          .frame(width: Theme.reach, height: Theme.reach)
          .contentShape(.rect)
      }
      .buttonStyle(.press)
      .disabled(isEmpty)
      .accessibilityLabel("Send")
    }
    .padding(.leading, 14)
    .well(radius: Theme.panelRadius)
    .overlay {
      RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1)
    }
    .motion(Motion.fast, value: isEmpty)
    // The prompt stays whole.
    .dynamicTypeSize(...DynamicTypeSize.accessibility2)
  }
}
