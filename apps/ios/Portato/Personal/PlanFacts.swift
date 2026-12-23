import PortatoKit
import SwiftUI

/// Everything that a job does, in full: what the person turns on with a button must be on the screen.
struct PlanFacts: View {
  let input: JobInput
  /// The plan in words: ``PersonalTimes/when(_:)``.
  let when: String
  let isBriefOff: Bool
  /// False where the title stands above it already.
  var hasTitle = true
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
    let new = facts(input, when)
    guard let old else { return new }
    let isUnknown = input.isUnknown || old.input.isUnknown
    let before = facts(old.input, old.when)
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

  private func facts(_ input: JobInput, _ when: String) -> [Fact] {
    var facts = [Fact(name: "When", text: PlainText.words(when))]
    if hasTitle { facts.insert(Fact(name: "Title", text: PlainText.words(input.title)), at: 0) }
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
    let place = input.place(isBriefOff: isBriefOff)
    if !input.isUnknown { facts.append(Fact(name: "Goes to", text: PersonalWords.goes(place))) }
    // It comes once, when it is done, and then a notification is right at any hour.
    guard input.kind != .task else { return facts }
    if input.atNight, place == .message { facts.append(Fact(name: "At night", text: "Notifies in the quiet hours too")) }
    facts.append(Fact(name: "Stops", text: PersonalWords.stops(input)))
    return facts
  }
}

/// The next three times of a plan that repeats, asked from the computer, because it has the clock and the rules. Also
/// why a plan cannot work.
struct NextTimes: View {
  let input: JobInput
  /// The stored job of the plan; nil for a new one.
  let job: String?
  let store: PersonalStore
  let isOnline: Bool
  /// Its one time is over. The answer of before is old then.
  var isPast = false
  /// Above it, but only while it says something.
  let gap: CGFloat
  @State private var preview: Preview?

  private struct Preview {
    var input: JobInput
    var next: [Date] = []
    /// Why the plan cannot work, in a sentence of the computer.
    var problem: String?
  }

  private struct Ask: Equatable {
    var input: JobInput
    var isOnline: Bool
    var isPast: Bool
  }

  /// What comes once has its time in the plan already.
  private var next: [Date] { if case .once = input.plan { [] } else { preview?.next ?? [] } }

  var body: some View {
    let next = next, problem = preview?.problem
    VStack(alignment: .leading, spacing: 8) {
      if !next.isEmpty {
        let times = store.times()
        VStack(alignment: .leading, spacing: 2) {
          Text("Next times").font(.ui(.caption, .medium)).foregroundStyle(Theme.secondary)
          ForEach(Array(next.enumerated()), id: \.offset) { _, date in
            Text(PersonalWords.line(times.planned(date))).font(.ui(.subheadline)).monospacedDigit()
              .fixedSize(horizontal: false, vertical: true)
          }
        }
        .accessibilityElement(children: .combine)
      }
      if let problem { ProblemLine(text: PlainText.words(problem), tone: .warning) }
    }
    .padding(.top, next.isEmpty && problem == nil ? 0 : gap)
    .opacity(preview?.input == input ? 1 : 0.5)
    .task(id: Ask(input: input, isOnline: isOnline, isPast: isPast)) {
      guard isOnline else { return }
      // Typing and turning a wheel change the plan many times.
      if preview != nil { try? await Task.sleep(for: .milliseconds(400)) }
      guard !Task.isCancelled else { return }
      do throws(RemoteError) {
        let answer = try await store.preview(input, of: job)
        if !Task.isCancelled { preview = Preview(input: input, next: answer.next, problem: answer.problem) }
      } catch {
        // After any other error the facts of the plan stay, and the computer checks them again with the button.
        guard !Task.isCancelled, case .refused(let message, _, _, 422) = error else { return }
        preview = Preview(input: input, problem: message)
      }
    }
  }
}
