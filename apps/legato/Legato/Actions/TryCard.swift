import LegatoKit
import SwiftUI

/// A sample text and the live answer under it, so that a person sees what a change of the words does.
struct TryCard: View {
  static let id = "try"

  let action: WritingAction
  /// The answer comes under the sample, so the page must make room for it.
  let started: () -> Void
  @Environment(AppModel.self) private var app
  @State private var sample = Self.sample
  @State private var run: ActionRun?
  /// The words that gave the answer on the screen.
  @State private var tried: String?
  @State private var side = AnswerCard.Side.text
  @State private var fixing: ProblemPage?

  private static let sample = """
    Hi Tom, I just wanted to quickly check if you maybe had some time to look at the plan I sent last week? We really \
    need to order the tiles until Friday, otherwise the bathroom will not be ready before your parents come.
    """

  private var isOld: Bool { tried != nil && tried != action.instruction }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      CardHeading(title: "Try it").id(Self.id)
      TextBox(label: "Sample text", prompt: "A text to try it on", text: $sample, lines: 2...8)
      if let run, run.phase != .idle {
        Group {
          if let problem = run.problem {
            ProblemCard(problem: problem, page: $fixing, again: start).padding(16).card()
          } else {
            AnswerCard(run: run, side: $side).opacity(isOld ? 0.55 : 1)
          }
        }
        .transition(.rise)
      }
      HStack(spacing: 12) {
        Button(run?.isWorking == true ? "Stop" : tried == nil ? "Try" : "Try again") {
          if run?.isWorking == true { run?.stop() } else { start() }
        }
        .buttonStyle(.portato(isOld || tried == nil ? .primary : .secondary, wide: false, scales: true))
        .disabled(action.instruction.allSatisfy(\.isWhitespace) || sample.allSatisfy(\.isWhitespace))
        if isOld {
          Text("You changed the words since this answer.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .transition(.opacity)
        }
      }
      .padding(.top, 4)
    }
    .problemPages($fixing, again: start)
    .startsAgain(run)
    .motion(Motion.smooth, value: run?.phase)
    .motion(Motion.fast, value: isOld)
    .onDisappear { run?.stop() }
    #if DEBUG
      .onAppear { if Demo.openAction != nil { start(scrolls: false) } }
    #endif
  }

  private func start() { start(scrolls: true) }

  private func start(scrolls: Bool) {
    Keyboard.hide()
    let run = run ?? ActionRun(engine: app.engine)
    self.run = run
    tried = action.instruction
    run.start(action, on: sample)
    if scrolls { started() }
  }
}
