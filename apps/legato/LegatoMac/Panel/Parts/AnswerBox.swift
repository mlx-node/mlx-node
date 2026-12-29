import LegatoKit
import SwiftUI

/// The answer of one model, with what can be done with it.
struct AnswerBox: View {
  let model: PanelModel
  let answer: PanelAnswer

  private var run: ActionRun { answer.run }
  private var isMain: Bool { answer.pick == nil }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if answer.isStarting, run.answer.isEmpty {
        EngineStart(model: model)
      } else if let problem = run.problem {
        ProblemBox(problem: problem, isMain: isMain, change: { model.change(since: answer) }) { model.again(answer) }
      } else if run.answer.isEmpty, run.phase == .idle {
        HintLine(text: "It was stopped before the first word.")
      } else {
        AnswerText(model: model, answer: answer)
        if run.phase == .stopped { HintLine(text: "You stopped it here. The answer is not complete.") }
      }
      if let problem = model.problem(ofVoice: answer.id) {
        // The question about a company is long, and its title is larger than the answer.
        if case .model(.needsConsent) = problem {
          Hairline().padding(.horizontal, -PanelPart<EmptyView>.edge).padding(.vertical, 4)
        }
        VoiceHint(model: model, id: answer.id)
      }
      if !isUnsent { AnswerTools(model: model, answer: answer) }
    }
    .padding(.horizontal, PanelPart<EmptyView>.edge)
    .padding(.top, 14)
    .padding(.bottom, isUnsent ? 14 : 6)
    .frame(maxWidth: .infinity, alignment: .leading)
    // The tools go down with the height of the panel when a line comes.
    .motion(Motion.smooth, value: run.answer)
    .motion(Motion.smooth, value: run.phase)
    .motion(Motion.fast, value: answer.showsChanges)
    .accessibilityElement(children: .contain)
    .accessibilityLabel(answer.source?.words ?? "Answer")
    .onChange(of: run.phase) {
      if run.phase == .done, isMain { AccessibilityNotification.Announcement("The answer is ready").post() }
    }
  }

  /// The line under it would say that somebody got the text. A compared answer keeps it as its name.
  private var isUnsent: Bool { isMain && run.answer.isEmpty && run.problem?.isBeforeSending == true }
}

/// The words of an answer. Before the first one, the last answer to the same text stands there, or the waiting lines.
private struct AnswerText: View {
  let model: PanelModel
  let answer: PanelAnswer
  /// While the model writes, the text is never lower than it was, so the panel does not shrink and grow again.
  @State private var height: CGFloat = 0

  var body: some View {
    let run = answer.run
    let old = run.answer.isEmpty ? answer.old : nil
    let isSpoken = model.voice.speaking == answer.id && !answer.showsChanges
    ZStack(alignment: .topLeading) {
      if run.answer.isEmpty, old == nil {
        WaitLines(line: PanelText.line(model.textSize)).transition(.fillText)
      } else {
        ReadingText(
          text: old?.text ?? run.answer, pieces: answer.showsChanges ? run.changes : [], size: model.textSize,
          language: old == nil ? model.answerLanguage : old?.language, word: isSpoken ? model.voice.word : nil,
          isLive: run.isWorking, isOld: old != nil, label: old == nil ? "Answer" : "Last answer"
        )
        .opacity(old == nil ? 1 : 0.45)
        .transition(.focus)
      }
    }
    .motion(Motion.fast, value: run.answer.isEmpty)
    .frame(minHeight: run.isWorking ? height : nil, alignment: .top)
    // A new line comes to the screen only as fast as the tools under it make room.
    .clipShape(Rectangle().inset(by: -4))
    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
  }
}

private struct AnswerTools: View {
  let model: PanelModel
  let answer: PanelAnswer

  var body: some View {
    let run = answer.run
    // After a problem the half that came is not on the screen.
    let isShown = !run.answer.isEmpty && run.problem == nil
    ToolRow(source: answer.source, isSent: !run.answer.isEmpty || run.problem?.isBeforeSending != true) {
      if run.isWorking || answer.isStarting {
        PanelIcon("Stop", icon: "stop.circle", keys: isMain ? "⌘." : nil, act: answer.stop)
        if run.isWorking { WritingMark("Writing") }
      } else {
        if isShown {
          SpeakIcon(model: model, id: answer.id) { model.speak(answer) }
          // The answer to an older text can have what the person took out of it.
          CopyIcon(model: model, text: run.answer, id: answer.id)
            .disabled(model.isChanged)
            .opacity(model.isChanged ? 0.4 : 1)
        }
        if run.problem == nil {
          PanelIcon("Try again", icon: "arrow.clockwise", keys: isMain ? "⌘T" : nil) { model.again(answer) }
        }
        if run.phase == .done, !run.changes.isEmpty {
          PanelIcon(
            answer.showsChanges ? "Show the new text" : "Show what changed",
            icon: answer.showsChanges ? "text.alignleft" : "plus.forwardslash.minus", part: "changes"
          ) { answer.showsChanges.toggle() }
        }
        if !isMain, model.hasPlace, isShown {
          let canReplace = answer.canReplace && !model.isChanged
          Button { model.replace(with: run.answer) } label: {
            Text("Replace").font(.ui(.footnote, .medium))
              .foregroundStyle(canReplace ? Theme.foreground : Theme.tertiary)
              .padding(.horizontal, 8)
              .frame(minHeight: 30)
          }
            .buttonStyle(.glide("replace"))
            .disabled(!canReplace)
            .help("Put this answer in the place of your text")
        }
      }
    }
  }

  private var isMain: Bool { answer.pick == nil }
}

/// The buttons under an answer, and who gave it.
private struct ToolRow<Tools: View>: View {
  let source: AnswerSource?
  var isSent = true
  @ViewBuilder let tools: Tools

  var body: some View {
    HStack(spacing: 12) {
      GlideArea(radius: 10) { HStack(spacing: 0) { tools.transition(.swap) } }
      Spacer(minLength: 0)
      if let source { SourceLine(source: source, isSent: isSent) }
    }
    .frame(minHeight: 30)
    // The ones that go and the ones that come move with the row.
    .geometryGroup()
    // The icons stand on the edge of the text.
    .padding(.leading, -8)
  }
}

/// The model works.
private struct WritingMark: View {
  let words: String

  init(_ words: String) { self.words = words }

  var body: some View {
    Text(words).font(.ui(.footnote)).foregroundStyle(Theme.secondary).shimmer().padding(.leading, 4)
      .accessibilityHidden(true)
  }
}

/// The corrections of the check in the text, with the reasons under it.
struct CheckBox: View {
  let model: PanelModel
  let check: CheckRun
  let answer: PanelAnswer

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      if answer.isStarting {
        PanelPart { EngineStart(model: model) }
      } else if let problem = check.problem {
        PanelPart {
          ProblemBox(problem: problem, isMain: true, change: { model.change(since: answer) }) {
            model.start(isNew: true)
          }
        }
      }
      if check.isComplete, check.corrections.isEmpty {
        HStack(spacing: 12) {
          DrawnCheck(size: 32)
          Text("No mistakes found").font(.ui(.body, .medium))
        }
        .padding(.horizontal, PanelPart<EmptyView>.edge).padding(.top, 14).padding(.bottom, 8)
        .accessibilityElement(children: .combine)
      } else if check.problem == nil && !answer.isStarting || !check.corrections.isEmpty {
        if hasProblem { Hairline() }
        PanelPart {
          VStack(alignment: .leading, spacing: 8) {
            ReadingText(text: check.source, pieces: check.changes, size: model.textSize, label: "The corrected text")
              .shimmer(check.isWorking, low: 0.55)
            if !check.isWorking, !check.isComplete, check.problem == nil {
              HintLine(text: "You stopped it here. The check is not complete.")
            }
          }
        }
        ForEach(check.corrections, id: \.place) { correction in
          Hairline()
          HStack(alignment: .firstTextBaseline, spacing: 8) {
            SuggestionReason(kind: correction.kind, reason: correction.reason)
              .padding(.vertical, 9)
              .frame(maxWidth: .infinity, alignment: .leading)
            Button { check.skip(correction) } label: {
              Text("Skip").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
                .padding(.horizontal, 10)
                .frame(minHeight: 28)
            }
            .buttonStyle(.quiet())
            .environment(\.controlRadius, 10)
            .accessibilityHint("Leaves this sentence as it is")
          }
          .padding(.leading, PanelPart<EmptyView>.edge).padding(.trailing, 8).padding(.vertical, 2)
        }
        if !check.corrections.isEmpty { Hairline() }
      }
      if !isUnsent {
        ToolRow(source: isOnlyDevice ? nil : answer.source) {
          if check.isWorking || answer.isStarting {
            PanelIcon("Stop", icon: "stop.circle", keys: "⌘.", act: model.stop)
            if check.isWorking { WritingMark("Checking") }
          } else {
            if let corrected = model.copyable { CopyIcon(model: model, text: corrected, id: PanelAnswer.mainId) }
            if check.problem == nil {
              PanelIcon("Check again", icon: "arrow.clockwise", keys: "⌘T") { model.start(isNew: true) }
            }
          }
        }
        .padding(.horizontal, PanelPart<EmptyView>.edge)
        .padding(.vertical, check.corrections.isEmpty ? 0 : 6)
        .padding(.bottom, check.corrections.isEmpty ? 6 : 0)
      }
    }
    .motion(Motion.smooth, value: check.corrections)
    .motion(Motion.smooth, value: check.isComplete)
    .accessibilityElement(children: .contain)
    .onChange(of: check.isComplete) {
      guard check.isComplete else { return }
      AccessibilityNotification.Announcement(check.corrections.isEmpty ? "No mistakes found" : "The check is ready")
        .post()
    }
  }

  private var hasProblem: Bool { check.problem != nil || answer.isStarting }

  /// The corrections are from this Mac, and no model got the text. After another problem a part of it can be there.
  private var isOnlyDevice: Bool {
    switch check.problem {
    case .needsConsent, .notSetUp: true
    default: false
    }
  }

  private var isUnsent: Bool { check.corrections.isEmpty && check.problem?.isBeforeSending == true }
}

/// The engine of the person's own computer cannot answer yet, and is asked again by itself.
private struct EngineStart: View {
  let model: PanelModel

  var body: some View {
    PanelProblem(
      title: "The engine is starting",
      // A text that the person changed waits for Return.
      advice: model.isChanged
        ? "This can take a minute. Start again with the text that you changed."
        : "This can take a minute. The answer comes by itself.",
      tone: nil)
  }
}
