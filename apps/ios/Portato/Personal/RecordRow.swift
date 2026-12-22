import PortatoKit
import SwiftUI

/// What one tool call saved, set or changed. A proposal is a card while it waits for the person.
struct RecordRow: View {
  let call: PersonalCall
  let actions: PersonalActions

  private var store: PersonalStore { actions.store }

  var body: some View {
    if let id = call.head?.draft {
      let job = store.job(id)
      if let job, job.isProposed, store.thread.newestProposals[id] == call.call {
        ProposalCard(job: job, actions: actions)
      } else {
        line(proposal(job))
      }
    } else if let head = call.head, let words = words(head) {
      line(words)
    }
  }

  private struct Line {
    var icon: String
    var text: String
    var detail = ""
    /// The change that Undo takes back.
    var change: Int?
    var job: String?
  }

  @ViewBuilder private func line(_ line: Line) -> some View {
    if line.change == nil, let job = line.job, store.job(job) != nil {
      Button { actions.openJob(job) } label: {
        row(line) {
          Image(systemName: "chevron.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary).accessibilityHidden(true)
        }
      }
      .buttonStyle(.plain)
      .accessibilityHint("Shows the details")
    } else {
      row(line) {
        if let change = line.change {
          AsyncButton { await actions.undo(change) } label: {
            Text("Undo").font(.ui(.footnote, .medium)).frame(minWidth: 44, minHeight: 28).contentShape(.rect)
          }
          .buttonStyle(.row)
          .accessibilityLabel("Undo: \(line.text)")
        }
      }
    }
  }

  private func row(_ line: Line, @ViewBuilder end: () -> some View) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      ToolMark(icon: .symbol(line.icon))
      VStack(alignment: .leading, spacing: 2) {
        Text(line.text).font(.ui(.subheadline, .medium))
        if !line.detail.isEmpty { Text(line.detail).font(.ui(.subheadline)).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.leading)
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      end()
    }
    .padding(.horizontal, 12)
    .padding(.vertical, 11)
    .frame(minHeight: 44)
    .contentShape(.rect)
    .card(radius: Theme.panelRadius)
  }

  /// A card without buttons: an older one of the same job, or one that got its answer.
  private func proposal(_ job: PersonalJob?) -> Line {
    let title = PlainText.oneLine(job?.title ?? call.title)
    let icon = call.tool == .draftMonitor ? "eye" : call.tool == .startTask ? "bolt" : "repeat"
    let text: String
    switch job?.state {
    case nil: text = store.jobs == nil ? "Proposed" : "Not turned on"
    case .on, .paused: text = job?.proposal == nil ? "On" : "Proposed"
    case .draft: text = "Proposed"
    case .ended: text = "Ended"
    }
    return Line(icon: icon, text: text, detail: title, job: job?.id)
  }

  private func words(_ head: PersonalHead) -> Line? {
    let title = PlainText.oneLine(call.title)
    switch head {
    case .saved(_, let change): return note("Saved a note", change)
    case .known: return Line(icon: "note.text", text: "The note was there already", detail: title)
    case .forgotten(_, let change): return note("Forgot a note", change)
    case .reminder(let job, let at):
      return Line(icon: "bell", text: "Reminder set for \(time(at))", detail: title, job: job)
    case .task(let job, let at):
      return Line(
        icon: "bolt", text: at.map { "Task set for \(time($0))" } ?? "Started a task", detail: title, job: job)
    case .changed(let job):
      let isMonitor = call.tool == .draftMonitor
      return Line(
        icon: isMonitor ? "eye" : "repeat", text: isMonitor ? "Changed a monitor" : "Changed a routine",
        detail: self.title(job), job: job)
    case .jobSet(let job, let state, let until): return Line(
      icon: "switch.2", text: set(state, until), detail: self.title(job), job: job)
    case .draft, .refused: return nil
    }
  }

  private func note(_ text: String, _ change: Int) -> Line {
    let known = store.changes[change]
    let words = PlainText.visible(known?.text ?? call.title)
    return Line(
      icon: "note.text", text: known?.isUndone == true ? "\(text), and took it back" : text, detail: words,
      // Changes older than 30 days have no Undo any more.
      change: known.map(\.isUndone) == false ? change : nil)
  }

  private func title(_ job: String) -> String {
    switch job {
    case "brief": "The brief"
    case "all": "All routines and monitors"
    default: PlainText.oneLine(store.job(job)?.title ?? call.title)
    }
  }

  private func set(_ state: PersonalHead.JobSwitch, _ until: LocalTime?) -> String {
    switch state {
    case .on: "Turned on"
    case .off: "Turned off"
    case .paused: until.map { "Paused until \(time($0))" } ?? "Paused"
    }
  }

  private func time(_ time: LocalTime) -> String { time.date().map { PersonalWords.time($0) } ?? "" }
}
