import LegatoKit
import SwiftUI

/// The answer of an action: it grows while the model writes. When it is complete, the person can see what changed.
struct AnswerCard: View {
  enum Side: String, CaseIterable { case changes = "Changes", text = "Text" }

  let run: ActionRun
  @Binding var side: Side

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Group {
        if run.answer.isEmpty {
          AnswerWait().opacity(run.phase == .idle ? 0 : 1)
        } else if side == .changes, !run.changes.isEmpty {
          DiffText(pieces: run.changes)
        } else {
          // A selection would take the words for VoiceOver away from the text with the changes.
          Text(run.answer).textSelection(.enabled)
        }
      }
      .font(.ui(.body))
      .lineSpacing(5)
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      if run.phase == .stopped {
        Text("You stopped it here. The answer is not complete.")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary).transition(.opacity)
      }
      if run.phase == .done, !run.changes.isEmpty {
        Group {
          #if os(macOS)
            Segments(title: "Show", choices: Side.allCases.map { ($0, $0.rawValue) }, picked: $side)
          #else
            Picker("Show", selection: $side) {
              ForEach(Side.allCases, id: \.self) { Text($0.rawValue) }
            }
            .pickerStyle(.segmented)
            .frame(maxWidth: 220)
          #endif
        }
        .transition(.opacity)
      }
    }
    .padding(16)
    .card()
    .motion(Motion.standard, value: run.phase)
    .motion(Motion.fast, value: side)
    .accessibilityElement(children: .contain)
  }
}

/// Three lines where the first words will stand.
struct AnswerWait: View {
  @ScaledMetric(relativeTo: .body) private var height: CGFloat = 12
  /// For VoiceOver.
  private let words: String

  init(_ words: String = "The model writes") { self.words = words }

  var body: some View {
    VStack(alignment: .leading, spacing: height) {
      ForEach([12.0, 44, 150], id: \.self) { short in
        Capsule().fill(Theme.border).frame(height: height).padding(.trailing, short)
      }
    }
    .padding(.vertical, 6)
    .shimmer()
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(words)
  }
}
