import PortatoKit
import SwiftUI

/// Things to say to Personal, before the person said anything.
struct PersonalStarters: View {
  let draft: Draft
  /// The computer has a provider for web search.
  let hasWeb: Bool

  private struct Starter: Equatable {
    var text: String
    var icon: String
    var needsWeb = false
  }
  private typealias Topic = (name: String, starters: [Starter])

  private static let groups: [Topic] = [
    (
      "Remind",
      [
        Starter(text: "Remind me in 2 minutes to stretch", icon: "bell"),
        Starter(text: "Every Monday at 19:00: take out the bins", icon: "bell"),
      ]
    ),
    (
      "Watch",
      [
        Starter(text: "Tell me when this page changes: ", icon: "eye"),
        Starter(text: "Watch for news about battery research", icon: "eye", needsWeb: true),
      ]
    ),
    (
      "Prepare",
      [
        Starter(text: "Every weekday at 8:00, three good articles about ", icon: "repeat", needsWeb: true),
        Starter(text: "Look something up for me tonight: ", icon: "bolt", needsWeb: true),
      ]
    ),
    (
      "Remember",
      [
        Starter(text: "I am vegetarian", icon: "note.text"),
        Starter(text: "Always answer me in short sentences", icon: "note.text"),
      ]
    ),
  ]
  /// What cannot work yet stands last, under its own name.
  private static let groupsWithoutWeb: [Topic] =
    groups.map { ($0.name, $0.starters.filter { !$0.needsWeb }) }.filter { !$0.starters.isEmpty }
    + [("With web search", groups.flatMap(\.starters).filter(\.needsWeb))]

  var body: some View {
    VStack(alignment: .leading, spacing: 20) {
      ForEach(hasWeb ? Self.groups : Self.groupsWithoutWeb, id: \.name) { group in
        VStack(alignment: .leading, spacing: 8) {
          GroupLabel(title: group.name)
          VStack(spacing: 0) {
            ForEach(group.starters, id: \.text) { starter in
              if starter != group.starters.first { Theme.borderSubtle.frame(height: 1).padding(.leading, 42) }
              row(starter.text, starter.icon)
            }
          }
          .card(radius: Theme.panelRadius)
        }
      }
    }
    .padding(.top, 24)
    .frame(maxWidth: .infinity, alignment: .leading)
  }

  private func row(_ text: String, _ icon: String) -> some View {
    Button {
      draft.text = text
      draft.focus()
    } label: {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        ToolMark(icon: .symbol(icon))
        Text(text.hasSuffix(" ") ? String(text.dropLast()) + "…" : text).multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .font(.ui(.subheadline))
      .padding(.horizontal, 12)
      .padding(.vertical, 11)
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(draft.hasText && !Self.groups.contains { $0.starters.contains { $0.text == draft.text } })
    .accessibilityHint("Puts the words in the message box")
  }
}
