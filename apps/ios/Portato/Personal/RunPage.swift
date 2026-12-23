import PortatoKit
import SwiftUI

/// What a routine or a monitor found once, also when no message told it.
struct RunPage: View {
  let id: String
  let actions: PersonalActions
  @State private var detail: RunDetail?
  @State private var problem: String?
  @State private var isGone = false

  private var isOnline: Bool { actions.session.link.isOnline }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        if let detail { content(detail.run, detail.output) } else if isGone {
          Text("This is not kept any more.").foregroundStyle(Theme.secondary).frame(maxWidth: .infinity).padding(40)
        } else if problem == nil, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the result")
        }
        if let problem { LoadProblem(title: "The result did not load", text: problem) { Task { await load() } } }
        if detail == nil, !isGone, !isOnline { MissingLine(host: actions.session.host.name) }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle("Result")
    .navigationBarTitleDisplayMode(.inline)
    .task(id: isOnline) { await load() }
  }

  private func load() async {
    guard isOnline else { return }
    problem = nil
    do throws(RemoteError) {
      detail = try await actions.store.open(run: id)
    } catch {
      if case .refused(_, _, _, 404) = error { isGone = true } else if error != .disconnected { problem = error.message }
    }
  }

  @ViewBuilder private func content(_ run: PersonalRun, _ output: RunDetail.Output?) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(PlainText.words(run.title)).font(.display(.title3)).displayTracking(19).accessibilityAddTraits(.isHeader)
      Text("\(PersonalWords.name(run)) · \(PersonalWords.line(PersonalWords.time(run.at)))").font(.ui(.subheadline))
        .foregroundStyle(Theme.secondary)
      if !run.why.isEmpty { Text(PlainText.words(run.why)).font(.ui(.subheadline)).foregroundStyle(Theme.secondary) }
    }
    .fixedSize(horizontal: false, vertical: true)
    if let output {
      VStack(alignment: .leading, spacing: 8) {
        GroupLabel(title: "What it wrote")
        VStack(alignment: .leading, spacing: 10) {
          if !output.message.isEmpty { MessageText(text: output.message) }
          if let report = output.report { MessageText(text: report) }
          if let question = output.question {
            Text(PlainText.words(question)).font(.ui(.body, .medium)).fixedSize(horizontal: false, vertical: true)
          }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card(radius: Theme.panelRadius)
      }
    }
    if !run.sources.isEmpty { SourceChips(sources: run.sources) }
    FlowLayout(spacing: 8) {
      if let message = run.messageId { Button("Open the message") { actions.openMessage(message) } }
      if let job = actions.store.job(run.jobId) {
        Button("Open its \(PersonalWords.name(job.kind).lowercased())") { actions.openJob(job.id) }
      }
    }
    .buttonStyle(.portato(.secondary, wide: false))
  }
}
