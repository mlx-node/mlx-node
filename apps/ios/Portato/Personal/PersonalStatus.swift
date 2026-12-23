import PortatoKit
import SwiftUI

/// The line under the title bar: what works now, or why something waits, with the button that solves it.
struct PersonalStatusLine: View {
  let actions: PersonalActions
  let isOnline: Bool

  private var session: HostSession { actions.session }
  private var store: PersonalStore { actions.store }

  private enum Status: Equatable {
    case offline(since: Date)
    case works(run: String, title: String, step: String)
    case waits(count: Int, why: WaitReason)
    case paused(until: Date?)
  }

  private var status: Status? {
    guard let state = store.state, state.isRunning else { return nil }
    if !isOnline { return store.heardAt.map { .offline(since: $0) } }
    if let run = state.running { return .works(run: run.runId, title: run.title, step: run.step) }
    if let waiting = state.waiting, let why = waiting.why { return .waits(count: waiting.count, why: why) }
    if state.isPaused { return .paused(until: state.pausedUntil) }
    return nil
  }

  var body: some View {
    let status = status
    Group {
      if let status {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          mark(status)
          SideBySide(spacing: 8) {
            Text(text(status)).fixedSize(horizontal: false, vertical: true)
              .frame(maxWidth: .infinity, alignment: .leading)
            button(status)
          }
        }
        .font(.ui(.footnote))
        .foregroundStyle(Theme.secondary)
        .padding(.horizontal, 16)
        .padding(.vertical, 4)
        .frame(minHeight: 36)
        .background(Theme.background)
        .readableWidth()
        .transition(.opacity)
        .accessibilityElement(children: .contain)
      }
    }
    .motion(Motion.smooth, value: status)
  }

  @ViewBuilder private func mark(_ status: Status) -> some View {
    switch status {
    case .offline: StatusDot(color: Theme.tertiary)
    case .works: StatusDot(color: Theme.success, isPulsing: true)
    case .waits: StatusDot(color: Theme.warning)
    case .paused: Image(systemName: "pause.circle").accessibilityHidden(true)
    }
  }

  private func text(_ status: Status) -> String {
    switch status {
    // The banner above it says that the computer is away.
    case .offline(let since): return "Last updated \(PersonalWords.time(since))"
    case .works(_, let title, let step):
      let name = PlainText.cutMiddle(PlainText.wordsLine(title), to: 48)
      let step = PlainText.cutMiddle(PlainText.wordsLine(step), to: 80)
      return step.isEmpty ? "Works on “\(name)”" : "Works on “\(name)” · \(step)"
    case .waits(let count, let why):
      let why = PersonalWords.why(why, host: session.host.name)
      guard count > 1 else { return why }
      return "\(why.hasSuffix(".") ? String(why.dropLast()) : why) · \(count) things wait"
    case .paused(let until):
      return "\(store.times().paused(until: until)). Reminders still come."
    }
  }

  @ViewBuilder private func button(_ status: Status) -> some View {
    switch status {
    case .works(let run, _, _):
      press("Stop", "It did not stop.") { [store] () throws(RemoteError) in try await store.stop(run: run) }
    case .waits(_, .engineOff):
      press("Start engine", "The engine did not start.") { [session] () throws(RemoteError) in
        try await session.startEngine()
      }
    case .paused:
      press("Resume", "It is still paused.") { [store] () throws(RemoteError) in try await store.resume() }
    default: EmptyView()
    }
  }

  private func press(
    _ title: String, _ failure: String, _ action: @escaping () async throws(RemoteError) -> Void
  ) -> some View {
    AsyncButton { await actions.notice.run(failure, action) } label: {
      Text(title).font(.ui(.footnote, .medium)).foregroundStyle(Theme.foreground)
        .frame(minWidth: 44, minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .padding(.vertical, -4)
  }
}

/// At the top of the lists: they are those of the last link.
struct AwayLine: View {
  let session: HostSession

  var body: some View {
    let isAway = session.tellsLinkIsDown
    Group {
      if isAway {
        ProblemLine(text: PersonalWords.away(session.host.name, since: session.personal.heardAt), tone: .warning)
          .padding(.horizontal, 20)
          .padding(.vertical, 8)
          .background(Theme.background)
          .readableWidth()
          .transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: isAway)
  }
}
