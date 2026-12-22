import PortatoKit
import SwiftUI

/// The routines, monitors, reminders and tasks, with their switches. New ones are made in words.
struct JobsPage: View {
  let actions: PersonalActions
  private var store: PersonalStore { actions.store }

  private struct Group: Identifiable {
    let title: String
    let jobs: [PersonalJob]
    var id: String { title }
  }

  private var groups: [Group] {
    let jobs = store.jobs ?? []
    let kinds: [(String, JobKind)] = [
      ("Routines", .routine), ("Monitors", .monitor), ("Reminders", .reminder), ("Tasks", .task),
    ]
    let live = kinds.map { title, kind in Group(title: title, jobs: jobs.filter { $0.kind == kind && $0.state != .ended }) }
    let all = live + [Group(title: "Ended", jobs: jobs.filter { $0.state == .ended })]
    return all.filter { !$0.jobs.isEmpty }
  }

  var body: some View {
    let groups = groups
    ScrollView {
      LazyVStack(alignment: .leading, spacing: 24) {
        if store.jobs != nil {
          ForEach(groups) { group in
            VStack(alignment: .leading, spacing: 8) {
              GroupLabel(title: group.title)
              VStack(spacing: 0) {
                ForEach(group.jobs) { job in
                  if job.id != group.jobs.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 12) }
                  JobRow(job: job, actions: actions)
                }
              }
              .card(radius: Theme.panelRadius)
            }
          }
          if groups.isEmpty {
            Text("Nothing yet. Say it in the message box, for example “Every Monday at 19:00: take out the bins”.")
              .font(.ui(.subheadline)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
              .frame(maxWidth: .infinity).padding(.vertical, 40)
          }
        } else if store.failures[.jobs] == nil, actions.session.link.isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the routines")
        }
        if let failure = store.failures[.jobs] { ProblemLine(text: failure) }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle("Routines and monitors")
    .navigationBarTitleDisplayMode(.inline)
    .task { await store.use(.jobs) }
  }
}

private struct JobRow: View {
  let job: PersonalJob
  let actions: PersonalActions

  var body: some View {
    HStack(spacing: 12) {
      Button {
        actions.openJob(job.id)
      } label: {
        VStack(alignment: .leading, spacing: 4) {
          Text(PlainText.wordsLine(job.title)).font(.ui(.subheadline, .medium)).lines(2)
          Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lines(3)
          if job.isProposed { StateBadge(text: "Waits for you", tone: .warning) }
          if let problem = job.problem {
            Text(PlainText.wordsLine(problem)).font(.ui(.footnote)).foregroundStyle(Theme.warning).lines(2)
          }
        }
        .multilineTextAlignment(.leading)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      if job.state == .on || job.state == .paused { JobSwitch(job: job, actions: actions).labelsHidden() }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 11)
    .frame(minHeight: 48)
  }

  private var detail: String { JobWords.line(job) }
}

/// On and paused.
private struct JobSwitch: View {
  let job: PersonalJob
  let actions: PersonalActions
  /// What the person picked, until the computer says it.
  @State private var picked: Bool?

  var body: some View {
    Toggle("On", isOn: Binding(get: { picked ?? (job.state == .on) }, set: set))
      .tint(Theme.success)
      .disabled(picked != nil || !actions.session.link.isOnline)
      .accessibilityLabel(PlainText.wordsLine(job.title))
  }

  private func set(_ isOn: Bool) {
    picked = isOn
    Task {
      await actions.notice.run { [store = actions.store] () throws(RemoteError) in
        try await store.setJob(job.id, isOn ? .on : .paused)
      }
      picked = nil
    }
  }
}

private enum JobWords {
  /// The plan and the next time.
  static func line(_ job: PersonalJob) -> String {
    var parts = [PlainText.wordsLine(job.when)]
    if let live = job.live {
      parts.append(live.state == .running ? "running" : PersonalWords.waits(job.waiting))
    } else if job.state == .paused {
      parts.append(job.pausedUntil.map { "paused until \(PersonalWords.time($0))" } ?? "paused")
    } else if job.state == .on, let next = job.nextAt {
      parts.append("next \(PersonalWords.time(next))")
    } else if job.state == .ended {
      parts.append("ended")
    }
    return parts.filter { !$0.isEmpty }.joined(separator: " · ")
  }
}

/// One job: what it does, its switch and its last runs.
struct JobPage: View {
  let id: String
  let actions: PersonalActions
  @Environment(\.dismiss) private var dismiss
  @State private var found: (job: PersonalJob, runs: [PersonalRun])?
  @State private var problem: String?
  @State private var isGone = false

  private var store: PersonalStore { actions.store }
  private var isOnline: Bool { actions.session.link.isOnline }
  /// The list has it with each change, but only for a week after its end.
  private var job: PersonalJob? { store.job(id) ?? found?.job }

  /// The runs are old when one of these moved.
  private struct Version: Equatable {
    var isOnline: Bool
    var isListed: Bool
    var live: PersonalRun?
    var last: PersonalRun?
  }

  var body: some View {
    let job = job
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        if let job { content(job) } else if isGone {
          Text("This one is no longer there.").foregroundStyle(Theme.secondary).frame(maxWidth: .infinity).padding(40)
        } else if problem == nil, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading")
        }
        if let problem { ProblemLine(text: problem) }
        if job == nil, !isGone, !isOnline { MissingLine(host: actions.session.host.name) }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle(job.map { PersonalWords.name($0.kind) } ?? "")
    .navigationBarTitleDisplayMode(.inline)
    .task { await store.use(.jobs) }
    .task(id: Version(isOnline: isOnline, isListed: store.job(id) != nil, live: job?.live, last: job?.last)) { await load() }
  }

  private func load() async {
    guard isOnline else { return }
    do throws(RemoteError) {
      let answer = try await store.open(job: id)
      if !Task.isCancelled { (found, problem) = (answer, nil) }
    } catch {
      guard !Task.isCancelled else { return }
      if case .refused(_, _, _, 404) = error {
        (isGone, found) = (true, nil)
      } else if error != .disconnected {
        problem = error.message
      }
    }
  }

  @ViewBuilder private func content(_ job: PersonalJob) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(PlainText.words(job.title)).font(.display(.title3)).displayTracking(19).accessibilityAddTraits(.isHeader)
      Text(JobWords.line(job)).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
    }
    .fixedSize(horizontal: false, vertical: true)
    if job.isProposed { ProposalCard(job: job, actions: actions) }
    if let problem = job.problem { ProblemLine(text: PlainText.words(problem), tone: .warning) }
    if let live = job.live { working(live, job) }
    if job.state != .draft {
      buttons(job)
      VStack(alignment: .leading, spacing: 12) {
        JobFacts(input: job.input, when: job.when)
        if let quote = job.quote, !quote.isEmpty {
          Text("“\(PlainText.words(quote))”").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true).accessibilityLabel("Your words: \(PlainText.words(quote))")
        }
        if job.kind == .reminder {
          Text("It comes while Portato runs on \(actions.session.host.name).")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          if job.state != .ended { SilentLine(session: actions.session) }
        }
      }
      .padding(14)
      .card(radius: Theme.panelRadius)
    }
    if let runs = found?.runs, !runs.isEmpty { history(runs, job.kind) }
  }

  private func working(_ run: PersonalRun, _ job: PersonalJob) -> some View {
    HStack(spacing: 8) {
      StatusDot(color: run.state == .running ? Theme.success : Theme.warning, isPulsing: run.state == .running)
      Text(run.state == .running ? "Running" : PersonalWords.line(PersonalWords.waits(job.waiting)))
      Spacer(minLength: 8)
      AsyncButton {
        await actions.notice.run("It did not stop.") { [store] () throws(RemoteError) in try await store.stop(run: run.id) }
      } label: {
        Text("Stop").font(.ui(.footnote, .medium)).frame(minWidth: 44, minHeight: 44).contentShape(.rect)
      }
      .buttonStyle(.row)
      .disabled(!isOnline)
    }
    .font(.ui(.subheadline))
    .padding(.horizontal, 14)
    .card(radius: Theme.panelRadius)
  }

  private func buttons(_ job: PersonalJob) -> some View {
    FlowLayout(spacing: 8) {
      if job.state == .ended || job.state == .paused {
        AsyncButton(job.state == .ended ? "Turn on again" : "Turn on") { await set(job, .on) }
      } else {
        AsyncButton("Pause") { await set(job, .paused) }
      }
      if job.kind != .reminder, job.live == nil {
        AsyncButton("Run now") {
          await actions.notice.run("It did not start.") { [store] () throws(RemoteError) in try await store.run(job.id) }
        }
      }
      if job.kind != .reminder {
        Menu("Change") {
          Button("Title and time", systemImage: "clock") { actions.edit(job) }
          Button("Something else", systemImage: "text.bubble") { actions.ask(PersonalSubject(job)) }
        }
        .menuStyle(.button)
      } else {
        Button("Change") { actions.edit(job) }
      }
      AsyncButton("Delete") { if await actions.delete(job) { dismiss() } }
    }
    .buttonStyle(.portato(.secondary, wide: false))
    .disabled(!isOnline)
  }

  private func set(_ job: PersonalJob, _ state: JobState) async {
    await actions.notice.run { [store] () throws(RemoteError) in try await store.setJob(job.id, state) }
  }

  private func history(_ runs: [PersonalRun], _ kind: JobKind) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Last runs")
      VStack(spacing: 0) {
        ForEach(runs) { run in
          if run.id != runs.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 12) }
          if let message = run.messageId {
            Button { actions.openMessage(message) } label: { row(run, kind, isOpenable: true) }.buttonStyle(.row)
          } else {
            row(run, kind, isOpenable: false)
          }
        }
      }
      .card(radius: Theme.panelRadius)
    }
  }

  private func row(_ run: PersonalRun, _ kind: JobKind, isOpenable: Bool) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      StatusDot(color: PersonalWords.tone(run.result).color, isPulsing: run.state == .running)
      SideBySide {
        VStack(alignment: .leading, spacing: 2) {
          Text(PersonalWords.name(run, of: kind)).font(.ui(.subheadline, .medium))
          if !run.why.isEmpty {
            Text(PlainText.words(run.why)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
        }
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        Text(PersonalWords.time(run.at)).font(.ui(.caption)).foregroundStyle(Theme.tertiary).monospacedDigit()
      }
      if isOpenable {
        Image(systemName: "chevron.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary).accessibilityHidden(true)
      }
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 11)
    .contentShape(.rect)
    .accessibilityElement(children: .combine)
  }
}
