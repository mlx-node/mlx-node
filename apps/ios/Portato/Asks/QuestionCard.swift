import PortatoKit
import SwiftUI

/// The agent's own questions, one at a time.
struct QuestionCard: View {
  let ask: AskContext
  let request: QuestionAsk
  @State private var page = 0
  @State private var answers: [Answer]
  @State private var arm = CardArm()
  @FocusState private var isTyping: Bool

  private struct Answer: Equatable {
    var picks: Set<Int> = []
    var isOther = false
    var other = ""

    var reply: InteractionAnswer.Picks? {
      let text = other.trimmingCharacters(in: .whitespacesAndNewlines)
      let own = isOther && !text.isEmpty ? text : nil
      return picks.isEmpty && own == nil ? nil : InteractionAnswer.Picks(picks: picks.sorted(), other: own)
    }
  }

  init(ask: AskContext, body: QuestionAsk) {
    self.ask = ask
    request = body
    _answers = State(initialValue: body.questions.map { _ in Answer() })
  }

  private var count: Int { request.questions.count }
  private var answered: Int { answers.count { $0.reply != nil } }
  private var replies: [InteractionAnswer.Picks?] { answers.map(\.reply) }

  var body: some View {
    AskCard(
      icon: "questionmark.bubble",
      title: count == 1 ? "The agent has a question" : "The agent has \(count) questions", ask: ask, showsMeta: false
    ) {
      if count > 1 {
        Text("Question \(page + 1) of \(count)").font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
      }
      if request.questions.indices.contains(page) { question(request.questions[page]).id(page) }
      notes
    } buttons: {
      AskButtons {
        if page > 0 { Button("Back") { page -= 1 }.buttonStyle(.portato(.secondary)) } else if isShort { skip }
        if page < count - 1 {
          Button("Next") { page += 1 }.buttonStyle(.portato(answers[page].reply == nil ? .secondary : .primary))
        } else {
          AsyncButton(count == 1 ? "Send answer" : "Send answers") {
            guard arm.isReady else { return }
            _ = await ask.send(.answers(replies), count == 1 ? "Answer sent" : "Answers sent", .success)
          }
          .buttonStyle(.portato())
          .disabled(answered == 0)
        }
      }
      if !isShort {
        AskButtons {
          skip
          if request.planMode {
            AsyncButton("Talk it over") {
              _ = await ask.send(.discuss(replies), "The agent waits for your message", .neutral)
            }
            .buttonStyle(.portato(.plain))
            AsyncButton("Plan now") { _ = await ask.send(.planNow(replies), "The agent writes the plan", .neutral) }
              .buttonStyle(.portato(.plain))
          }
        }
      }
    }
    .motion(Motion.smooth, value: page)
  }

  /// Skip fits beside the main button.
  private var isShort: Bool { page == 0 && !request.planMode }
  private var skip: some View {
    AsyncButton(count == 1 ? "Skip" : "Skip all") { _ = await ask.send(.skipQuestions, "Skipped", .neutral) }
      .buttonStyle(.portato(.plain))
  }

  @ViewBuilder private func question(_ question: QuestionAsk.Question) -> some View {
    Text(PlainText.visible(question.text)).font(.ui(.subheadline, .medium))
      .fixedSize(horizontal: false, vertical: true)
    if question.multi { AskNote("Pick any that apply.") }
    VStack(spacing: 0) {
      ForEach(Array(question.options.enumerated()), id: \.offset) { index, option in
        let (label, isBest) = Self.label(option.label)
        ChoiceRow(
          title: label, detail: PlainText.visible(option.description), tag: isBest ? "Recommended" : nil,
          isMulti: question.multi, isPicked: answers[page].picks.contains(index)
        ) { pick(index, question) }
        Divider().overlay(Theme.border)
      }
      ChoiceRow(title: "Other", isMulti: question.multi, isPicked: answers[page].isOther) {
        answers[page].isOther.toggle()
        if answers[page].isOther, !question.multi { answers[page].picks = [] }
        isTyping = answers[page].isOther
      }
      if answers[page].isOther {
        TextField("Type your own answer…", text: $answers[page].other, axis: .vertical)
          .lineLimit(1...5)
          .padding(.vertical, 10)
          .field()
          .focused($isTyping)
          .padding([.horizontal, .bottom], 12)
      }
    }
    .card(radius: Theme.wellRadius)
    .sensoryFeedback(.selection, trigger: answers[page].picks)
    if !question.multi, let pick = answers[page].picks.first, question.options.indices.contains(pick),
      let preview = question.options[pick].preview, !preview.isEmpty
    {
      AskWell(title: "Preview: \(Self.label(question.options[pick].label).0)", text: preview)
    }
  }

  private func pick(_ index: Int, _ question: QuestionAsk.Question) {
    isTyping = false
    if question.multi {
      answers[page].picks.formSymmetricDifference([index])
    } else {
      answers[page].picks = answers[page].picks == [index] ? [] : [index]
      answers[page].isOther = false
    }
  }

  @ViewBuilder private var notes: some View {
    if count > 1 { AskNote("\(answered) of \(count) answered") }
    AskNote("Skip: the agent goes on with its best guess.")
    if request.planMode {
      AskNote("Talk it over: the agent stops asking and waits for your message.")
      AskNote("Plan now: it writes the plan with what it has.")
    }
    AskNote("With no answer it goes on by itself after a while (30 minutes by default).")
  }

  private static func label(_ label: String) -> (String, Bool) {
    let mark = " (Recommended)"
    return label.hasSuffix(mark)
      ? (PlainText.oneLine(String(label.dropLast(mark.count))), true) : (PlainText.oneLine(label), false)
  }
}
