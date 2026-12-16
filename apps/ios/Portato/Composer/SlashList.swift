import PortatoKit
import SwiftUI

extension Slash.AppCommand {
  var about: String {
    switch self {
    case .compact: "Summarize older messages"
    case .context: "Show context and usage"
    case .fork: "Copy this conversation"
    case .plan: "Plan first: the agent plans before it edits."
    case .recap: "Where things stand"
    case .rewind: "Rewind to the last message…"
    }
  }
}

/// The commands that fit what the person types after a `/`.
struct SlashList: View {
  let typed: String
  let app: [Slash.AppCommand]
  /// The agent's own commands; nil until the host says them.
  let agent: [AgentCommand]?
  let mode: ChatMode
  let run: (Slash.AppCommand) -> Void
  let insert: (String) -> Void
  /// Five rows and a half: the half row says that there is more.
  @ScaledMetric(relativeTo: .footnote) private var limit: CGFloat = 286

  private struct Row: Identifiable {
    var id: String { name }
    let name: String
    let about: String
    var hint: String?
    var app: Slash.AppCommand?
  }

  private var groups: [(title: String, rows: [Row])] {
    let own = app.map { Row(name: $0.rawValue, about: $0.about, app: $0) }
    let names = Set(own.map(\.name))
    let others = (mode == .work ? agent ?? [] : []).filter { !names.contains($0.name.lowercased()) }
    func rows(_ kind: AgentCommand.Kind) -> [Row] {
      others.filter { $0.kind == kind }.map {
        Row(name: $0.name, about: PlainText.firstLine($0.about), hint: $0.hint.map(PlainText.oneLine))
      }
    }
    let word = typed.lowercased()
    return [
      ("Commands", (own + rows(.builtin)).sorted { $0.name < $1.name }), ("Skills", rows(.skill)),
      ("Workflows", rows(.workflow)),
    ].map { group in (group.0, group.1.filter { word.isEmpty || $0.name.lowercased().contains(word) }) }
      .filter { !$0.1.isEmpty }
  }

  var body: some View {
    let groups = groups
    VStack(spacing: 0) {
      if groups.isEmpty {
        Text("No such command here.").font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(14)
          .frame(maxWidth: .infinity, alignment: .leading)
      } else {
        HeightCap(limit: limit) {
          ScrollView {
            VStack(alignment: .leading, spacing: 0) {
              ForEach(groups, id: \.title) { group in
                GroupLabel(title: group.title).padding(.horizontal, 14).padding(.top, 12).padding(.bottom, 2)
                ForEach(group.rows) { row($0) }
              }
            }
            .padding(.bottom, 8)
          }
          .scrollIndicatorsFlash(onAppear: true)
        }
        if mode == .work, agent == nil {
          Theme.border.frame(height: 1)
          Text("More after the first message").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
            .padding(.horizontal, 14).padding(.vertical, 10)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
      }
    }
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Commands")
  }

  private func row(_ row: Row) -> some View {
    Button {
      if let app = row.app { run(app) } else { insert(row.name) }
    } label: {
      VStack(alignment: .leading, spacing: 1) {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          Text("/\(PlainText.oneLine(row.name))").font(.code(.footnote, .medium)).foregroundStyle(Theme.foreground)
          if let hint = row.hint { Text(hint).font(.code(.caption)).foregroundStyle(Theme.tertiary).lineLimit(1) }
        }
        if !row.about.isEmpty {
          Text(row.about).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lineLimit(1)
        }
      }
      .padding(.horizontal, 14)
      .padding(.vertical, 6)
      .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
  }
}

/// As high as its content, up to a limit and to the room above the keyboard.
private struct HeightCap: Layout {
  let limit: CGFloat

  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let ideal = subviews.first?.sizeThatFits(ProposedViewSize(width: proposal.width, height: nil)) ?? .zero
    return CGSize(width: proposal.width ?? ideal.width, height: min(ideal.height, limit, proposal.height ?? limit))
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    subviews.first?.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size))
  }
}
