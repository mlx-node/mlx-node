import SwiftUI

struct TranslateStep: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(
        title: "Use it on selected text",
        text: """
          With any keyboard and in any app: select text and tap Translate. Legato opens with the translation, a check \
          and your actions.
          """)
      SelectionPicture()
      VStack(alignment: .leading, spacing: 0) {
        NumberedStep(number: 1, text: "Open the settings of Legato.").row()
        RowLine()
        NumberedStep(number: 2, text: "Tap **Default Translation App**.").row()
        RowLine()
        NumberedStep(number: 3, text: "Pick **Legato**.").row()
      }
      .card()
      if app.setup.isTranslateSeen {
        StateBadge(text: "Ready", tone: .success)
      } else if app.setup.isTranslatePicked {
        Text("Now select text in any app and tap Translate. This page says Ready after that.")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
    }
    .onAppear { app.setup.refresh() }
  }
}

/// Selected text with the menu of iOS over it.
private struct SelectionPicture: View {
  var body: some View {
    VStack(spacing: 10) {
      HStack(spacing: 0) {
        item("Copy")
        line
        item("Translate").font(.ui(.footnote, .bold))
        line
        item("Look Up")
      }
      .foregroundStyle(Theme.foreground)
      .background(Theme.surface, in: .capsule)
      .overlay { Capsule().strokeBorder(Theme.borderStrong, lineWidth: 1) }
      Text(Self.words).font(.ui(.body)).foregroundStyle(Theme.secondary)
    }
    .dynamicTypeSize(...DynamicTypeSize.xxxLarge)
    .frame(maxWidth: .infinity)
    .padding(.vertical, 24)
    .well(radius: Theme.cardRadius)
    .accessibilityHidden(true)
  }

  private static let words: AttributedString = {
    var picked = AttributedString("See you at the lake")
    picked.foregroundColor = Theme.foreground
    picked.backgroundColor = Theme.info.opacity(0.2)
    return picked + AttributedString(" tomorrow")
  }()

  private func item(_ name: String) -> some View {
    Text(name).font(.ui(.footnote)).padding(.horizontal, 14).padding(.vertical, 9)
  }
  private var line: some View { Rectangle().fill(Theme.border).frame(width: 1, height: 18) }
}
