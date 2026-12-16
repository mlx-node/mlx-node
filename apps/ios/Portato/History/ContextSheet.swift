import PortatoKit
import SwiftUI

/// How full the model's window is, and with what.
struct ContextSheet: View {
  let store: ThreadStore
  let model: ChatModel?
  /// Why Compact now is off; nil when it may run.
  let compactOff: String?
  let compact: () -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var use: ContextUse?
  @State private var problem: String?

  /// Parts of one kind share a color. The order is the order of the request.
  private enum Group: Int, CaseIterable {
    case setup, files, summary, messages, answers, tools
    var name: String {
      switch self {
      case .setup: "System prompt and tools"
      case .files: "Files and memory"
      case .summary: "Summary"
      case .messages: "Your messages"
      case .answers: "Answers and thinking"
      case .tools: "Tool calls and results"
      }
    }
    var color: Color { Theme.series[rawValue] }
    init(_ kind: ContextUse.Part.Kind) {
      switch kind {
      case .system, .tools: self = .setup
      case .files: self = .files
      case .summary: self = .summary
      case .user, .attachments, .pictures: self = .messages
      case .replies, .thinking: self = .answers
      case .toolCalls, .toolResults, .background: self = .tools
      }
    }
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if let use { content(use) } else if problem == nil { ProgressView().frame(maxWidth: .infinity).padding(40) }
          if let problem { ProblemLine(text: problem) }
        }
        .padding(20)
      }
      .background(Theme.surface)
      .navigationTitle("Context")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .task {
      do throws(RemoteError) { use = try await store.contextUse() } catch { problem = error.message }
    }
  }

  @ViewBuilder private func content(_ use: ContextUse) -> some View {
    let window = model?.contextTokens
    let total = use.used ?? use.parts.map(\.tokens).reduce(0, +)
    VStack(alignment: .leading, spacing: 12) {
      VStack(alignment: .leading, spacing: 2) {
        Text((use.isMeasured ? "" : "~") + Formats.tokens(total)).font(.display(.title)).displayTracking(28).monospacedDigit()
        if let window, window > 0 {
          Text("of \(Formats.tokens(window)) tokens · \(Formats.percent(Double(total) / Double(window)))")
            .font(.ui(.subheadline)).foregroundStyle(Theme.secondary).monospacedDigit()
        } else {
          Text("The window of this model is not known yet.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        }
      }
      if let window, window > 0 { bar(use, total: total, window: window) }
      if let percent = use.autoCompactPercent {
        Text("Compacts by itself at \(Int(percent.rounded()))%").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
      }
    }
    if use.parts.isEmpty {
      Text("Send a message to see the parts.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
    } else {
      VStack(spacing: 0) {
        ForEach(Group.allCases, id: \.self) { group in
          let own = use.parts.filter { Group($0.kind) == group }
          if !own.isEmpty { legend(group, own) }
        }
      }
      .padding(.vertical, 6)
      .card(radius: Theme.panelRadius)
    }
    VStack(alignment: .leading, spacing: 6) {
      Button("Compact now") {
        dismiss()
        compact()
      }
      .buttonStyle(.portato(.secondary))
      .disabled(compactOff != nil)
      Text(compactOff ?? "It writes a summary of the older messages and frees their place.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private func bar(_ use: ContextUse, total: Int, window: Int) -> some View {
    GeometryReader { proxy in
      let width = proxy.size.width
      ZStack(alignment: .leading) {
        HStack(spacing: 2) {
          if use.parts.isEmpty {
            Theme.accent.frame(width: width * min(1, Double(total) / Double(window)))
          }
          ForEach(Group.allCases, id: \.self) { group in
            let tokens = use.parts.filter { Group($0.kind) == group }.map(\.tokens).reduce(0, +)
            if tokens > 0 { group.color.frame(width: max(2, width * min(1, Double(tokens) / Double(window)) - 2)) }
          }
          Spacer(minLength: 0)
        }
        if let percent = use.autoCompactPercent {
          Theme.foreground.frame(width: 1.5).offset(x: width * min(1, percent / 100))
        }
      }
      .frame(width: width)
    }
    .frame(height: 14)
    .background(Theme.muted)
    .clipShape(.rect(cornerRadius: 4, style: .continuous))
    .accessibilityElement()
    .accessibilityLabel("Context window")
    .accessibilityValue(Formats.percent(Double(total) / Double(window)))
  }

  private func legend(_ group: Group, _ parts: [ContextUse.Part]) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack(spacing: 10) {
        RoundedRectangle(cornerRadius: 3, style: .continuous).fill(group.color).frame(width: 10, height: 10)
        Text(group.name)
        Spacer(minLength: 8)
        Text(Formats.tokens(parts.map(\.tokens).reduce(0, +))).foregroundStyle(Theme.secondary).monospacedDigit()
      }
      .font(.ui(.subheadline))
      if parts.count > 1 {
        Text(parts.map { "\(Self.name($0.kind)) \(Formats.tokens($0.tokens))" }.joined(separator: " · "))
          .font(.ui(.caption)).foregroundStyle(Theme.tertiary).monospacedDigit().padding(.leading, 20)
      }
    }
    .padding(.horizontal, 14)
    .padding(.vertical, 8)
    .accessibilityElement(children: .combine)
  }

  private static func name(_ kind: ContextUse.Part.Kind) -> String {
    switch kind {
    case .system: "System prompt"
    case .tools: "Tools"
    case .files: "Files and memory"
    case .summary: "Summary"
    case .user: "User messages"
    case .attachments: "Attachments"
    case .pictures: "Pictures"
    case .replies: "Assistant replies"
    case .thinking: "Thinking"
    case .toolCalls: "Tool calls"
    case .toolResults: "Tool results"
    case .background: "Background events"
    }
  }
}
