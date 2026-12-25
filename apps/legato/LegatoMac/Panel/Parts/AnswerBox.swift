import LegatoKit
import SwiftUI

/// The answer of one model, with what can be done with it.
struct AnswerBox: View {
  let model: PanelModel
  let answer: PanelAnswer
  /// The height of the waiting lines. The first words keep it, so the panel does not shrink and grow again.
  @State private var waitHeight: CGFloat?

  private var run: ActionRun { answer.run }
  private var isMain: Bool { answer.pick == nil }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      if answer.isStarting, run.answer.isEmpty {
        PanelProblem(
          title: "The engine is starting", advice: "This can take a minute. The answer comes by itself.", tone: nil)
      } else if let problem = run.problem {
        ProblemBox(problem: problem, isMain: isMain, change: { model.change(since: answer) }) { model.again(answer) }
      } else if run.answer.isEmpty, run.phase == .idle {
        HintLine(text: "It was stopped before the first word.")
      } else if run.answer.isEmpty {
        AnswerWait().padding(.trailing, 24)
          .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { waitHeight = $0 }
      } else {
        ReadingText(
          text: run.answer, pieces: answer.showsChanges ? run.changes : [], size: model.textSize,
          language: model.answerLanguage, word: isSpoken ? model.voice.word : nil, label: "Answer"
        )
        .frame(minHeight: run.isWorking ? waitHeight : nil, alignment: .top)
        if run.phase == .stopped { HintLine(text: "You stopped it here. The answer is not complete.") }
      }
      if let problem = model.problem(ofVoice: answer.id) {
        // The question about a company is long, and its title is larger than the answer.
        if case .model(.needsConsent) = problem {
          Divider().overlay(Theme.border).padding(.horizontal, -12).padding(.vertical, 2)
        }
        VoiceHint(model: model, id: answer.id)
      }
      if !isUnsent { AnswerTools(model: model, answer: answer) }
    }
    .padding(.horizontal, 12)
    .padding(.top, 12)
    .padding(.bottom, isUnsent ? 12 : 6)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card()
    .motion(Motion.standard, value: run.phase)
    .motion(Motion.fast, value: answer.showsChanges)
    .accessibilityElement(children: .contain)
    .accessibilityLabel(answer.source?.words ?? "Answer")
    .onChange(of: run.phase) {
      if run.phase == .done, isMain { AccessibilityNotification.Announcement("The answer is ready").post() }
    }
  }

  /// The line under it would say that somebody got the text. A compared answer keeps it as its name.
  private var isUnsent: Bool { isMain && run.answer.isEmpty && run.problem?.isBeforeSending == true }

  private var isSpoken: Bool { model.voice.speaking == answer.id && !answer.showsChanges }
}

private struct AnswerTools: View {
  let model: PanelModel
  let answer: PanelAnswer

  var body: some View {
    let run = answer.run
    // After a problem the half that came is not on the screen.
    let isShown = !run.answer.isEmpty && run.problem == nil
    HStack(spacing: 0) {
      HStack(spacing: 0) {
        if isShown {
          Group {
            SpeakIcon(model: model, id: answer.id) { model.speak(answer) }
            // The answer to an older text can have what the person took out of it.
            CopyIcon(model: model, text: run.answer, id: answer.id)
              .disabled(model.isChanged)
              .opacity(model.isChanged ? 0.4 : 1)
          }
          .disabled(run.isWorking)
          .opacity(run.isWorking ? 0.4 : 1)
        }
        if run.isWorking {
          PanelIcon("Stop", icon: "stop.circle", keys: isMain ? "⌘." : nil) { run.stop() }
        } else if run.problem == nil {
          PanelIcon("Try again", icon: "arrow.clockwise", keys: isMain ? "⌘T" : nil) { model.again(answer) }
        }
        if run.phase == .done, !run.changes.isEmpty {
          PanelIcon(
            answer.showsChanges ? "Show the new text" : "Show what changed",
            icon: answer.showsChanges ? "text.alignleft" : "plus.forwardslash.minus"
          ) { answer.showsChanges.toggle() }
        }
      }
      .padding(.leading, -7)
      if !isMain, model.hasPlace, isShown {
        Button("Replace") { model.replace(with: run.answer) }
          .buttonStyle(.row)
          .font(.ui(.footnote, .medium))
          .padding(.horizontal, 6)
          .foregroundStyle(answer.canReplace ? Theme.foreground : Theme.tertiary)
          .disabled(!answer.canReplace || model.isChanged)
          .help("Put this answer in the place of your text")
      }
      Spacer(minLength: 12)
      if let source = answer.source { SourceLine(source: source) }
    }
    .frame(minHeight: Theme.reach)
  }

  private var isMain: Bool { answer.pick == nil }
}

/// The corrections of the check in the text, with the reasons under it.
struct CheckBox: View {
  let model: PanelModel
  let check: CheckRun
  let answer: PanelAnswer

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      if let problem = check.problem {
        ProblemBox(problem: problem, isMain: true, change: { model.change(since: answer) }) {
          model.start(isNew: true)
        }
          .padding(.horizontal, 12).padding(.top, 12)
          .padding(.bottom, check.corrections.isEmpty && !isUnsent ? 0 : 12)
      }
      if check.isComplete, check.corrections.isEmpty {
        HStack(spacing: 12) {
          DrawnCheck(size: 32)
          Text("No mistakes found").font(.ui(.body, .medium))
        }
        .padding(.horizontal, 12).padding(.top, 14).padding(.bottom, 4)
        .accessibilityElement(children: .combine)
      } else if check.problem == nil || !check.corrections.isEmpty {
        ReadingText(text: check.source, pieces: check.changes, size: model.textSize, label: "The corrected text")
          .shimmer(check.isWorking, low: 0.55)
          .padding(.horizontal, 12).padding(.top, 12).padding(.bottom, 10)
        if !check.isWorking, !check.isComplete, check.problem == nil {
          HintLine(text: "You stopped it here. The check is not complete.")
            .padding(.horizontal, 12).padding(.bottom, 10)
        }
        ForEach(check.corrections, id: \.place) { correction in
          Divider().overlay(Theme.border)
          HStack(alignment: .firstTextBaseline, spacing: 8) {
            SuggestionReason(kind: correction.kind, reason: correction.reason)
              .padding(.vertical, 8)
              .frame(maxWidth: .infinity, alignment: .leading)
            Button("Skip") { check.skip(correction) }
              .font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
              .padding(.horizontal, 6)
              .frame(minHeight: Theme.reach)
              .buttonStyle(.row)
              .accessibilityHint("Leaves this sentence as it is")
          }
          .padding(.leading, 12).padding(.trailing, 6)
        }
        if !check.corrections.isEmpty { Divider().overlay(Theme.border) }
      }
      if !isUnsent {
        HStack(spacing: 0) {
          HStack(spacing: 0) {
            if let corrected = model.copyable { CopyIcon(model: model, text: corrected, id: PanelAnswer.mainId) }
            if check.isWorking {
              PanelIcon("Stop", icon: "stop.circle", keys: "⌘.") { check.stop() }
            } else if check.problem == nil {
              PanelIcon("Check again", icon: "arrow.clockwise", keys: "⌘T") { model.start(isNew: true) }
            }
          }
          .padding(.leading, -7)
          Spacer(minLength: 12)
          if let source = answer.source { SourceLine(source: source) }
        }
        .frame(minHeight: Theme.reach)
        .padding(.horizontal, 12).padding(.vertical, 6)
      }
    }
    .card()
    .motion(Motion.smooth, value: check.corrections)
    .motion(Motion.standard, value: check.isComplete)
    .accessibilityElement(children: .contain)
  }

  private var isUnsent: Bool { check.corrections.isEmpty && check.problem?.isBeforeSending == true }
}
