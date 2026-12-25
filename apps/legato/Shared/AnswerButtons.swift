import SwiftUI

/// Try again, Copy and the main button under an answer.
struct AnswerButtons: View {
  let run: ActionRun
  let main: String
  let act: () -> Void
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout = type.isAccessibilitySize ? AnyLayout(VStackLayout(spacing: 8)) : AnyLayout(HStackLayout(spacing: 8))
    layout {
      if run.isWorking {
        Button("Stop", action: run.stop).buttonStyle(.portato(.secondary, scales: true))
      } else {
        Button("Try again", action: run.again).buttonStyle(.portato(.secondary, scales: true))
        CopyWide(text: run.answer).disabled(run.answer.isEmpty)
      }
      Button(main, action: act)
        .buttonStyle(.portato(.primary, scales: true))
        // Half of an answer must not take the place of the whole text.
        .disabled(run.phase != .done)
    }
    .motion(Motion.fast, value: run.isWorking)
  }
}

/// Copies its text and says so for a moment.
struct CopyWide: View {
  let text: String
  var kind = PortatoButtonStyle.Kind.secondary
  var copied: () -> Void = {}
  @State private var copies = 0
  @State private var isCopied = false

  var body: some View {
    Button {
      Pasteboard.copy(text)
      copies += 1
      isCopied = true
      copied()
    } label: {
      Text(isCopied ? "Copied" : "Copy").contentTransition(.opacity)
    }
    .buttonStyle(.portato(kind, scales: true))
    .motion(Motion.fast, value: isCopied)
    .sensoryFeedback(.success, trigger: copies)
    .task(id: copies) {
      guard copies > 0 else { return }
      try? await Task.sleep(for: .seconds(1.6))
      if !Task.isCancelled { isCopied = false }
    }
  }
}
