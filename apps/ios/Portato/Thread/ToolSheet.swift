import PortatoKit
import SwiftUI

/// All of one tool call: the whole input, the change, and the output. It follows the call while it runs.
struct ToolSheet: View {
  let context: ThreadContext
  let index: Int
  let folder: String?
  @Environment(\.dismiss) private var dismiss

  private var call: ToolCall? {
    let entries = context.entries
    guard entries.indices.contains(index), case .tool(let call) = entries[index].body else { return nil }
    return call
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        if let call {
          VStack(alignment: .leading, spacing: 20) { sections(call, label(call)) }
            .padding(20)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
      }
      .background(Theme.surface)
      .navigationTitle(call.map(title) ?? "")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
  }

  private func title(_ call: ToolCall) -> String {
    let label = label(call)
    return label.verb(call) ?? label.object
  }

  private var inPersonal: Bool { context.personal != nil }
  private func label(_ call: ToolCall) -> ToolLabel { ToolLabel(call, folder: folder, inPersonal: inPersonal) }

  @ViewBuilder private func sections(_ call: ToolCall, _ label: ToolLabel) -> some View {
    if let fact = call.fact(isOver: !context.isBusy) {
      Badge(tone: fact.tone) { Text(fact.text) }
    }
    if let quiet = label.quiet { Badge(tone: .neutral) { Text(quiet) } }
    if let blocked = call.blocked, !blocked.isEmpty {
      ProblemLine(text: PlainText.visible(blocked), tone: .warning)
    }
    ForEach(Array(call.questions.enumerated()), id: \.offset) { _, question in
      VStack(alignment: .leading, spacing: 4) {
        Text(PlainText.visible(question.text)).font(.ui(.subheadline, .medium))
        Text(question.answer.map(PlainText.visible) ?? "No answer").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
    }
    if let whole = label.whole {
      ExactWell(title: label.wholeTitle, text: whole)
    }
    ForEach(Array(call.edits.enumerated()), id: \.offset) { _, edit in
      DiffView(
        edit: edit, status: call.isRunning ? "Not applied yet" : call.status == "failed" ? "Not applied" : nil)
    }
    if label.whole == nil, call.questions.isEmpty, let input = call.input, !input.isEmpty, input != "{}" {
      ExactWell(title: "Input", text: Self.readable(input))
    }
    ForEach(call.pictures) { picture in
      VStack(alignment: .leading, spacing: 8) {
        if let page = picture.page { GroupLabel(title: "Page \(page)") }
        LoadedPicture(box: .wide) { [store = context.store, agent = context.agent] in
          await store.picture(call: call.id, picture.id, session: agent)
        }
      }
    }
    if let task = context.store.state.live.tasks.first(where: { $0.id == call.task?.id }), !task.recent.isEmpty {
      VStack(alignment: .leading, spacing: 8) {
        GroupLabel(title: "Events (\(task.eventCount))")
        TaskEvents(task: task)
      }
    }
    // The agent writes there that the person refused the call.
    if call.edits.isEmpty, call.questions.isEmpty, !call.isRefusedByApp(inPersonal: inPersonal) { output(call) }
  }

  @ViewBuilder private func output(_ call: ToolCall) -> some View {
    if let output = call.output, !output.isEmpty {
      ExactWell(title: "Output", text: PlainText.visible(output), wraps: false)
      if call.truncated { Text("The output is cut.").font(.ui(.footnote)).foregroundStyle(Theme.tertiary) }
    } else if !call.isRunning, call.pictures.isEmpty {
      Text("No output.").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
    }
  }

  /// JSON on several lines; any other text as it is.
  private static func readable(_ input: String) -> String {
    guard let value = try? JSONSerialization.jsonObject(with: Data(input.utf8)),
      let data = try? JSONSerialization.data(
        withJSONObject: value, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
    else { return PlainText.visible(input) }
    return PlainText.visible(String(decoding: data, as: UTF8.self))
  }
}

/// A titled monospaced well with the whole text.
struct ExactWell: View {
  let title: String
  let text: String
  var wraps = true

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack {
        GroupLabel(title: title)
        Spacer()
        CopyButton(text: text, label: "Copy \(title.lowercased())").padding(.vertical, -12)
      }
      Group {
        if wraps {
          content.fixedSize(horizontal: false, vertical: true).frame(maxWidth: .infinity, alignment: .leading)
        } else {
          ScrollView(.horizontal) { content.fixedSize() }.scrollIndicators(.hidden)
        }
      }
      .well()
    }
  }

  private var content: some View {
    Text(text).font(.code(.footnote)).lineSpacing(3).textSelection(.enabled).padding(12)
  }
}
