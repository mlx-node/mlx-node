import PortatoKit
import SwiftUI

/// The routines, monitors, reminders and tasks, with their switches. New ones are made in words, a reminder also in the
/// menu of the thread.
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
        if let failure = store.failures[.jobs] {
          LoadProblem(title: "The routines did not load", text: failure) { store.reload(.jobs) }
        }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle("Routines and monitors")
    .navigationBarTitleDisplayMode(.inline)
    .task { await store.use(.jobs) }
    .task { await store.lookAgain(.jobs) }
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
          JobLine(job: job, actions: actions).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lines(3)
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

/// The plan of a job, and what it does now or next. The words change with the clock, and all have that of this phone.
private struct JobLine: View {
  let job: PersonalJob
  let actions: PersonalActions

  var body: some View {
    TimelineView(.everyMinute) { context in
      let when = actions.store.times(at: context.date).when(job)
      Text([when, now(context.date)].filter { !$0.isEmpty }.joined(separator: " · "))
    }
  }

  private func now(_ date: Date) -> String {
    if let live = job.live {
      return live.state == .running ? "Running" : PersonalWords.why(job.waiting, host: actions.session.host.name)
    }
    return switch job.state {
    case .draft: ""
    case .on: actions.store.next(job, at: date) ?? ""
    case .paused: actions.store.times(at: date).paused(until: job.pausedUntil)
    case .ended: job.wasNeverOn ? "Not turned on" : "Ended"
    }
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
  @State private var showsAllRuns = false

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
          Text("It is not there any more.").foregroundStyle(Theme.secondary).frame(maxWidth: .infinity).padding(40)
        } else if problem == nil, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading")
        }
        if let problem { LoadProblem(title: "The routine did not load", text: problem) { Task { await load() } } }
        if job == nil, !isGone, !isOnline { MissingLine(host: actions.session.host.name) }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle(job.map { PersonalWords.name($0.kind) } ?? "")
    .navigationBarTitleDisplayMode(.inline)
    .task { await store.use(.jobs) }
    .task { await store.lookAgain(.jobs) }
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
      JobLine(job: job, actions: actions).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
    }
    .fixedSize(horizontal: false, vertical: true)
    if job.isProposed { ProposalCard(job: job, actions: actions) }
    if let problem = job.problem { ProblemLine(text: PlainText.words(problem), tone: .warning) }
    if let live = job.live { working(live, job) }
    if job.state != .draft {
      buttons(job)
      VStack(alignment: .leading, spacing: 12) {
        PlanFacts(input: job.input, when: store.times().when(job), isBriefOff: store.isBriefOff, hasTitle: false)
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
    if let runs = found?.runs, job.state != .draft, !job.wasNeverOn { history(runs, job.kind) }
    if job.state != .draft { delete(job) }
  }

  private func working(_ run: PersonalRun, _ job: PersonalJob) -> some View {
    HStack(spacing: 8) {
      StatusDot(color: run.state == .running ? Theme.success : Theme.warning, isPulsing: run.state == .running)
      Text(run.state == .running ? "Running" : PersonalWords.why(job.waiting, host: actions.session.host.name))
        .fixedSize(horizontal: false, vertical: true)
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
      let isOver = job.state == .ended && job.hasPassed()
      if isOver {
        Button("Set a new time") { actions.edit(job) }.buttonStyle(.portato(.primary, wide: false))
      } else if job.state == .ended || job.state == .paused {
        AsyncButton(job.state == .ended && !job.wasNeverOn ? "Turn on again" : "Turn on") { await set(job, .on) }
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
      } else if !isOver {
        Button("Change") { actions.edit(job) }
      }
    }
    .buttonStyle(.portato(.secondary, wide: false))
    .disabled(!isOnline)
  }

  private func delete(_ job: PersonalJob) -> some View {
    AsyncButton {
      if await actions.delete(job) { dismiss() }
    } label: {
      Text("Delete this \(PersonalWords.name(job.kind).lowercased())").font(.ui(.subheadline, .medium))
        .foregroundStyle(isOnline ? Theme.danger : Theme.tertiary)
        .frame(maxWidth: .infinity, minHeight: 48).contentShape(.rect)
    }
    .buttonStyle(.row)
    .card(radius: Theme.panelRadius)
    .disabled(!isOnline)
  }

  private func set(_ job: PersonalJob, _ state: JobState) async {
    await actions.notice.run { [store] () throws(RemoteError) in try await store.setJob(job.id, state) }
  }

  private static let shownRuns = 5

  private func history(_ runs: [PersonalRun], _ kind: JobKind) -> some View {
    let shown = showsAllRuns ? runs[...] : runs.prefix(Self.shownRuns)
    return VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "History")
      if runs.isEmpty {
        Text("Nothing yet. What it does shows here, with the reason.").font(.ui(.subheadline))
          .foregroundStyle(Theme.secondary)
      } else {
        VStack(spacing: 0) {
          ForEach(shown) { run in
            if run.id != runs.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 12) }
            if let open = opens(run) {
              Button(action: open) { row(run, kind, isOpenable: true) }.buttonStyle(.row)
            } else {
              row(run, kind, isOpenable: false)
            }
          }
        }
        .card(radius: Theme.panelRadius)
      }
      if runs.count > Self.shownRuns {
        Button {
          showsAllRuns.toggle()
        } label: {
          Text(showsAllRuns ? "Show fewer" : "Show \(runs.count - Self.shownRuns) more").font(.ui(.footnote, .medium))
            .foregroundStyle(Theme.secondary).frame(maxWidth: .infinity, minHeight: 44).contentShape(.rect)
        }
        .buttonStyle(.row)
      }
    }
  }

  /// The message that it told, or what it wrote and told in none.
  private func opens(_ run: PersonalRun) -> (() -> Void)? {
    if let message = run.messageId { return { actions.openMessage(message) } }
    return run.result == .brief || run.result == .quiet ? { actions.openRun(run.id) } : nil
  }

  private func row(_ run: PersonalRun, _ kind: JobKind, isOpenable: Bool) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      StatusDot(color: PersonalWords.tone(run.result).color, isPulsing: run.state == .running)
      SideBySide {
        VStack(alignment: .leading, spacing: 2) {
          Text(PersonalWords.name(run)).font(.ui(.subheadline, .medium))
          if !run.why.isEmpty {
            Text(PlainText.words(run.why)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
          if let cause = PersonalWords.cause(run, of: kind) {
            Text(PersonalWords.line(cause)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          }
        }
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        Text(PersonalWords.line(PersonalWords.time(run.at))).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          .monospacedDigit()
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
