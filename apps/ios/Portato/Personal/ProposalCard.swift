import PortatoKit
import SwiftUI

/// A job or a change of one that the agent wrote and that waits for the person. Its whole text is on the card.
struct ProposalCard: View {
  let job: PersonalJob
  let actions: PersonalActions

  private var input: JobInput { job.proposal?.input ?? job.input }
  private var isChange: Bool { job.state != .draft }
  private var isOnline: Bool { actions.session.link.isOnline }
  private var store: PersonalStore { actions.store }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Image(systemName: PersonalWords.icon(job.kind)).foregroundStyle(Theme.secondary).accessibilityHidden(true)
        Text(heading).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
          .accessibilityAddTraits(.isHeader)
        Spacer(minLength: 0)
      }
      if let proposal = job.proposal, isChange {
        PlanFacts(
          input: proposal.input, when: proposal.when, isBriefOff: store.isBriefOff, old: (job.input, job.when))
      } else {
        PlanFacts(input: job.input, when: job.when, isBriefOff: store.isBriefOff)
      }
      NextTimes(input: input, job: job.id, store: store, isOnline: isOnline)
      if job.isFromPage {
        Text("Some of these words can come from a page or a file. Check them first.")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
      }
      if !isOnline {
        Text("\(actions.session.host.name) is not connected.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      buttons
    }
    .padding(14)
    .frame(maxWidth: .infinity, alignment: .leading)
    .proposal()
    .accessibilityElement(children: .contain)
  }

  private var heading: String {
    let name = PersonalWords.name(job.kind)
    return "\(isChange ? "Change of this" : "New") \(name.lowercased())"
  }

  private var buttons: some View {
    FlowLayout(spacing: 8) {
      // Nobody turns on what the card cannot show.
      if !input.isUnknown {
        AsyncButton(isChange ? "Use this" : "Turn on") { await actions.accept(job, true) }
          .buttonStyle(.portato(.primary, wide: false))
        change.buttonStyle(.portato(.secondary, wide: false))
      }
      AsyncButton("Not now") { await actions.accept(job, false) }.buttonStyle(.portato(.plain, wide: false))
    }
    .disabled(!isOnline)
  }

  /// The editor has the title and the time. Anything else goes in words, and the agent writes a new card.
  @ViewBuilder private var change: some View {
    if isChange || job.kind == .task {
      Button("Change") { actions.ask(PersonalSubject(job)) }.accessibilityHint("Say it in the message box")
    } else {
      Menu("Change") {
        Button("Title and time", systemImage: "clock") { actions.edit(job) }
        Button("Something else", systemImage: "text.bubble") { actions.ask(PersonalSubject(job)) }
      }
      .menuStyle(.button)
    }
  }
}
