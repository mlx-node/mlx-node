import PortatoKit
import SwiftUI

/// Adjacent tool calls in one hairline card.
struct ToolCard: View {
  let tools: [TranscriptRow.Tool]
  let isOver: Bool
  let folder: String?
  let inPersonal: Bool
  let open: (Int) -> Void

  var body: some View {
    VStack(spacing: 0) {
      ForEach(tools) { tool in
        if tool.id != tools.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 42) }
        ToolRow(tool: tool, isOver: isOver, folder: folder, inPersonal: inPersonal) { open(tool.id) }
      }
    }
    .card(radius: Theme.panelRadius)
  }
}

private struct ToolRow: View {
  let tool: TranscriptRow.Tool
  let isOver: Bool
  let folder: String?
  let inPersonal: Bool
  let open: () -> Void
  @Environment(\.dynamicTypeSize) private var size

  private var call: ToolCall { tool.call }
  private var isRunning: Bool { call.isRunning && !isOver }

  var body: some View {
    let label = ToolLabel(call, folder: folder, inPersonal: inPersonal)
    let fact = call.fact(isOver: isOver), mark = label.quiet ?? tool.mark
    Button(action: open) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        ToolMark(icon: label.icon)
        VStack(alignment: .leading, spacing: 2) {
          title(label)
          if let mark { Text(mark).font(.ui(.caption)).foregroundStyle(Theme.tertiary) }
          if size.isAccessibilitySize { facts(fact) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        if !size.isAccessibilitySize { facts(fact).layoutPriority(1) }
        state(label)
      }
      .font(.ui(.subheadline))
      .padding(.horizontal, 12)
      .padding(.vertical, 11)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(
      [label.verb(call), label.object, edits, fact?.text, mark].compactMap { $0 }.joined(separator: " "))
    .accessibilityValue(isRunning ? "Running" : label.isFailed ? "Failed" : label.quiet == nil ? "Done" : "")
    .accessibilityHint("Shows the details")
    .accessibilityAddTraits(.isButton)
  }

  private func title(_ label: ToolLabel) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      if let verb = label.verb(call) {
        Text(verb).font(.ui(.subheadline, .medium))
          .foregroundStyle(label.quiet == nil ? Theme.foreground : Theme.secondary)
          .shimmer(isRunning).layoutPriority(1)
      }
      if !label.object.isEmpty {
        Text(label.object)
          .font(label.isCode ? .code(.footnote) : .ui(.subheadline))
          .foregroundStyle(label.words == nil ? Theme.foreground : Theme.secondary)
          .truncationMode(label.keepsEnd ? .head : .tail)
      }
    }
    .lineLimit(size.isAccessibilitySize ? 2 : 1)
  }

  @ViewBuilder private func facts(_ fact: (text: String, tone: Tone)?) -> some View {
    HStack(spacing: 6) {
      if added > 0 || removed > 0 {
        if added > 0 { Text("+\(added)").foregroundStyle(Theme.success) }
        if removed > 0 { Text("−\(removed)").foregroundStyle(Theme.danger) }
      }
      if let fact {
        Text(fact.text).foregroundStyle(fact.tone == .neutral ? Theme.tertiary : fact.tone.color)
      }
    }
    .font(.ui(.footnote))
    .monospacedDigit()
    .lineLimit(1)
  }

  @ViewBuilder private func state(_ label: ToolLabel) -> some View {
    if isRunning {
      Spinner()
    } else if label.isFailed {
      Image(systemName: "xmark").font(.ui(.footnote, .medium)).foregroundStyle(Theme.danger)
    } else if call.isRunning || label.quiet != nil {
      Image(systemName: "minus").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
    } else {
      Image(systemName: "checkmark").font(.ui(.footnote, .medium)).foregroundStyle(Theme.success)
    }
  }

  private var added: Int { call.edits.reduce(0) { $0 + $1.added } }
  private var removed: Int { call.edits.reduce(0) { $0 + $1.removed } }
  private var edits: String? { added + removed > 0 ? "\(added) lines added, \(removed) lines removed" : nil }
}
