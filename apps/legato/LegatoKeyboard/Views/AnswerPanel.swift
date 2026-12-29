import LegatoKit
import SwiftUI

/// The answer while it streams, and what to do with it.
struct AnswerPanel: View {
  let model: KeyboardModel

  private var run: ActionRun { model.run }
  /// The answer is only to read or to copy.
  private var isNote: Bool { run.action?.result == .note || !canReplace }
  private var canReplace: Bool { model.source?.canBeReplaced ?? false }

  var body: some View {
    VStack(spacing: 8) {
      if let problem = run.problem {
        ProblemNote(problem: problem) { run.again() }.transition(.swap)
      } else {
        answer.transition(.swap)
        buttons
      }
    }
    .padding(.horizontal, 8)
    .padding(.bottom, 6)
    .motion(Motion.standard, value: run.phase)
  }

  private var answer: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 10) {
        if run.answer.isEmpty { AnswerWait() } else { Text(run.answer).lineSpacing(3) }
        if let hint {
          Text(hint).font(.ui(.footnote)).foregroundStyle(Theme.secondary).transition(.opacity)
        }
      }
      .font(.ui(.body))
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(14)
    }
    // A long answer shows its newest words.
    .defaultScrollAnchor(run.isWorking ? .bottom : .top, for: .sizeChanges)
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .card(radius: Theme.panelRadius)
  }

  private var hint: String? {
    if run.isWorking { return nil }
    if run.phase == .stopped { return "You stopped it here. The answer is not complete." }
    if canReplace { return nil }
    return "iOS shows only the first and the last sentence of a long selection. The answer has nothing from the middle."
  }

  private var buttons: some View {
    HStack(spacing: 8) {
      if run.isWorking {
        Button("Stop") {
          run.stop()
          if run.answer.isEmpty { model.backToActions() }
        }
        .buttonStyle(.portato(.secondary, scales: true))
      } else if isNote {
        CopyWide(text: run.answer)
        Button("Done") { model.close() }.buttonStyle(.portato(.primary, scales: true))
      } else {
        IconTap("Try again", icon: "arrow.clockwise") { run.again() }
        CopyWide(text: run.answer).disabled(run.answer.isEmpty)
        // Half of an answer must not take the place of the whole text.
        Button("Replace") { model.replace() }.buttonStyle(.portato(.primary, scales: true))
          .disabled(run.phase != .done)
      }
    }
    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
    .motion(Motion.fast, value: run.isWorking)
  }

  /// A symbol in the frame of a button.
  private struct IconTap: View {
    let name: String
    let icon: String
    let action: () -> Void

    init(_ name: String, icon: String, action: @escaping () -> Void) {
      (self.name, self.icon, self.action) = (name, icon, action)
    }

    var body: some View {
      Button(action: action) { LegatoIcon(icon, size: 20) }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
        .accessibilityLabel(name)
    }
  }
}
