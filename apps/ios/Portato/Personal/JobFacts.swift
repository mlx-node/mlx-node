import PortatoKit
import SwiftUI

/// Everything that a job does, in full: what the person turns on with a button must be on the screen.
struct JobFacts: View {
  let input: JobInput
  /// The plan in words, from the computer.
  let when: String
  /// The values before a change. Only what differs shows.
  var old: (input: JobInput, when: String)?

  private struct Fact: Identifiable {
    var name: String
    var text: String
    var isCode = false
    var old: String?
    var id: String { name }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      ForEach(facts) { fact in
        VStack(alignment: .leading, spacing: 2) {
          Text(fact.name).font(.ui(.caption, .medium)).foregroundStyle(Theme.secondary)
          if let old = fact.old {
            Text(old).font(font(fact)).strikethrough().foregroundStyle(Theme.tertiary)
              .accessibilityLabel("Before: \(old)")
          }
          Text(fact.text).font(font(fact)).textSelection(.enabled)
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
      }
      if input.isUnknown {
        ProblemLine(
          text: "This app does not know all that it does. Update Portato on this \(UIDevice.current.model).",
          tone: .warning)
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }

  private func font(_ fact: Fact) -> Font { fact.isCode ? .code(.footnote) : .ui(.subheadline) }

  private var facts: [Fact] {
    let new = Self.facts(input, when)
    guard let old else { return new }
    let isUnknown = input.isUnknown || old.input.isUnknown
    let before = Self.facts(old.input, old.when)
    let changed = new.compactMap { fact -> Fact? in
      let was = before.first { $0.name == fact.name }?.text
      guard was != fact.text else { return nil }
      var fact = fact
      fact.old = was ?? (isUnknown ? nil : "Nothing")
      return fact
    }
    // A fact that is not there can be one that this app does not know.
    if isUnknown { return changed }
    let gone = before.filter { fact in !new.contains { $0.name == fact.name } }
      .map { Fact(name: $0.name, text: "Nothing", old: $0.text) }
    return changed + gone
  }

  private static func facts(_ input: JobInput, _ when: String) -> [Fact] {
    var facts = [Fact(name: "Title", text: PlainText.words(input.title)), Fact(name: "When", text: PlainText.words(when))]
    if let target = input.target {
      let words = PersonalWords.target(target)
      facts.append(Fact(name: words.name, text: words.text, isCode: true))
      if case .page(_, let lookFor) = target {
        let words = PlainText.words(lookFor ?? "")
        facts.append(Fact(name: "Looks for", text: words.isEmpty ? "The whole page" : words))
      }
    }
    if !input.task.isEmpty { facts.append(Fact(name: "What it does", text: PlainText.words(input.task))) }
    guard input.kind != .reminder else { return facts }
    if !input.isUnknown { facts.append(Fact(name: "Reads", text: PersonalWords.reads(input))) }
    facts.append(Fact(name: "Tells you", text: PersonalWords.tells(input)))
    if !input.isUnknown { facts.append(Fact(name: "Goes to", text: PersonalWords.goes(input.delivery))) }
    if input.atNight { facts.append(Fact(name: "At night", text: "Notifies in the quiet hours too")) }
    if input.kind != .task {
      let stop = PlainText.words(input.stopWhen)
      facts.append(Fact(name: "Stops", text: stop.isEmpty ? "When you turn it off" : PersonalWords.line(stop)))
    }
    return facts
  }
}

/// The next three times of a plan, asked from the computer, because it has the clock and the rules.
struct NextTimes: View {
  let input: JobInput
  /// The agent wrote the plan, and the person did not turn it on.
  let isProposal: Bool
  let store: PersonalStore
  let isOnline: Bool
  @State private var preview: (input: JobInput, answer: JobPreview)?

  private struct Ask: Equatable {
    var input: JobInput
    var isOnline: Bool
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if let preview {
        if !preview.answer.next.isEmpty {
          VStack(alignment: .leading, spacing: 2) {
            Text("Next times").font(.ui(.caption, .medium)).foregroundStyle(Theme.secondary)
            ForEach(Array(preview.answer.next.enumerated()), id: \.offset) { _, date in
              Text(PersonalWords.line(PersonalWords.time(date))).font(.ui(.subheadline)).monospacedDigit()
            }
          }
          .accessibilityElement(children: .combine)
        }
        if let problem = preview.answer.problem { ProblemLine(text: PlainText.words(problem), tone: .warning) }
      }
    }
    .opacity(preview?.input == input ? 1 : 0.5)
    .task(id: Ask(input: input, isOnline: isOnline)) {
      guard isOnline else { return }
      // Typing and turning a wheel change the plan many times.
      if preview != nil { try? await Task.sleep(for: .milliseconds(400)) }
      guard !Task.isCancelled else { return }
      do throws(RemoteError) {
        let answer = isProposal ? try await store.times(of: input) : try await store.preview(input)
        if !Task.isCancelled { preview = (input, answer) }
      } catch {
        // The facts of the plan stay on the screen, and the computer checks them again with the button.
      }
    }
  }
}
