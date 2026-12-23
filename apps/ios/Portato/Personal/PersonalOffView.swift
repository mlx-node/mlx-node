import PortatoKit
import SwiftUI

/// Personal is off on the computer. Its notes and records are still there.
struct PersonalOffView: View {
  let session: HostSession
  let share: (URL) -> Void
  @State private var problem: String?

  var body: some View {
    PersonalMessagePage(
      icon: "power", title: "Personal is off",
      text: "Nothing runs and nothing reminds you. Your notes, reminders and routines are still on \(session.host.name)."
    ) {
      VStack(spacing: 8) {
        AsyncButton("Turn on") {
          await run { () throws(RemoteError) in try await session.personal.turn(on: true) }
        }
        .buttonStyle(.portato())
        AsyncButton("Export") {
          await run { () throws(RemoteError) in share(try await ExportFile.make(session.personal)) }
        }
        .buttonStyle(.portato(.secondary))
        if let problem { ProblemLine(text: problem) }
        Text("To delete everything, open Personal on \(session.host.name).")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(.top, 8)
      }
      .disabled(!session.link.isOnline)
    }
  }

  private func run(_ action: () async throws(RemoteError) -> Void) async {
    problem = nil
    do throws(RemoteError) { try await action() } catch { problem = error.message }
  }
}

/// What stops when Personal goes off.
enum OffWords {
  static func text(_ jobs: [PersonalJob]?, host: String) -> String {
    let on = (jobs ?? []).filter { $0.state == .on }
    let counts: [(JobKind, String, String)] = [
      (.reminder, "reminder", "reminders"), (.routine, "routine", "routines"), (.monitor, "monitor", "monitors"),
      (.task, "task", "tasks"),
    ]
    let parts = counts.compactMap { kind, one, many -> (count: Int, text: String)? in
      let count = on.count { $0.kind == kind }
      return count == 0 ? nil : (count, Formats.counted(count, one, many))
    }
    let end = "Your notes stay on \(host)."
    guard let last = parts.last else { return "Nothing runs any more. \(end)" }
    let names = parts.dropLast().map(\.text).joined(separator: ", ")
    let isOne = parts.count == 1 && last.count == 1
    return "\(names.isEmpty ? "" : names + " and ")\(last.text) \(isOne ? "stops" : "stop"). \(end)"
  }
}
