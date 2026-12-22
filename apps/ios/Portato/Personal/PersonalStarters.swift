import PortatoKit
import SwiftUI

/// Things to say to Personal, before the person said anything.
struct PersonalStarters: View {
  let draft: Draft

  private static let groups: [(name: String, icon: String, texts: [String])] = [
    ("Remind", "bell", ["Remind me in 2 minutes to stretch", "Every Monday at 19:00: take out the bins"]),
    ("Watch", "eye", ["Tell me when this page changes: ", "Watch for news about battery research"]),
    ("Prepare", "repeat", ["Every weekday at 8:00, three good articles about ", "Look something up for me tonight: "]),
    ("Remember", "note.text", ["I am vegetarian", "Always answer me in short sentences"]),
  ]

  var body: some View {
    VStack(alignment: .leading, spacing: 20) {
      ForEach(Self.groups, id: \.name) { group in
        VStack(alignment: .leading, spacing: 8) {
          GroupLabel(title: group.name)
          VStack(spacing: 0) {
            ForEach(group.texts, id: \.self) { text in
              if text != group.texts.first { Theme.borderSubtle.frame(height: 1).padding(.leading, 42) }
              row(text, group.icon)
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
    .disabled(draft.hasText && !Self.groups.contains { $0.texts.contains(draft.text) })
    .accessibilityHint("Puts the words in the message box")
  }
}
