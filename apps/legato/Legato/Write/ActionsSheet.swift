import LegatoKit
import SwiftUI

/// Picks an action for the selection or the whole text, shows its answer, and puts it into the text.
struct ActionsSheet: View {
  let model: EditorModel
  @State private var run: ActionRun
  @State private var isAnswerOpen = false
  @State private var words = ""
  @State private var detent = PresentationDetent.medium
  /// The part of the text when the sheet opened. The text cannot change behind it.
  @State private var target: (range: NSRange, text: String)
  @Environment(\.dismiss) private var dismiss

  /// More letters than the medium height shows.
  private static let longAnswer = 320

  init(model: EditorModel) {
    self.model = model
    _run = State(initialValue: ActionRun(engine: model.app.engine))
    _target = State(initialValue: model.target)
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 16) {
          TellField(text: $words) {
            start(WritingAction(name: words, instruction: words))
          }
          ActionGrid {
            ForEach(model.app.settings.actions.filter(\.isOfferedForWriting)) { action in
              ActionTile(action: action) { start(action) }
            }
          }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .readableWidth()
      }
      .scrollDismissesKeyboard(.interactively)
      .navigationTitle(model.hasSelection ? "Change the selected text" : "Change the text")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
      .navigationDestination(isPresented: $isAnswerOpen) {
        AnswerPage(run: run) { answer in
          model.replaceLater(target.range, with: answer)
          dismiss()
        } done: {
          dismiss()
        }
        .onDisappear { run.stop() }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large], selection: $detent)
    .presentationBackground(Theme.background)
    .onChange(of: run.answer.count > Self.longAnswer) { _, isLong in if isLong { detent = .large } }
    .presentationDragIndicator(.visible)
    #if DEBUG
      .onAppear { if let action = Demo.action { start(action) } }
    #endif
  }

  private func start(_ action: WritingAction) {
    Keyboard.hide()
    run.start(action, on: target.text)
    isAnswerOpen = true
  }
}

/// The answer of one action, and what to do with it.
private struct AnswerPage: View {
  let run: ActionRun
  let replace: (String) -> Void
  let done: () -> Void
  @State private var side = AnswerCard.Side.changes
  @State private var fixing: ProblemPage?

  private var isNote: Bool { run.action?.result == .note }

  var body: some View {
    ScrollView {
      Group {
        if let problem = run.problem {
          ProblemCard(problem: problem, page: $fixing, again: run.again).padding(16).card()
        } else {
          AnswerCard(run: run, side: $side)
        }
      }
      .padding(16)
      .readableWidth()
    }
    .problemPages($fixing, again: run.again)
    .startsAgain(run)
    .navigationTitle(run.action?.shownName ?? "")
    .navigationBarTitleDisplayMode(.inline)
    .bottomBar {
      if run.problem == nil {
        AnswerButtons(run: run, main: isNote ? "Done" : "Replace") { isNote ? done() : replace(run.answer) }
          .padding(.horizontal, 16)
      }
    }
    .sensoryFeedback(.selection, trigger: run.phase) { $1 == .done }
  }
}

extension View {
  /// Starts `run` again when the person comes back to the app and it was working when they left. iOS cuts the
  /// connections of an app that sleeps, so its answer ends in a problem that is not there.
  func startsAgain(_ run: ActionRun?) -> some View { modifier(StartsAgain(run: run)) }
}

private struct StartsAgain: ViewModifier {
  let run: ActionRun?
  @State private var wasWorking = false
  @Environment(\.scenePhase) private var phase

  func body(content: Content) -> some View {
    content.onChange(of: phase) { old, phase in
      if phase == .background {
        wasWorking = run?.isWorking == true
      } else if old == .background, wasWorking, let run {
        wasWorking = false
        // An answer that came to its end before the app slept stays.
        if run.isWorking || run.problem != nil { run.again() }
      }
    }
  }
}
