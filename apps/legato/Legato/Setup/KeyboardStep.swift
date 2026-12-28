import SwiftUI

struct KeyboardStep: View {
  @Environment(AppModel.self) private var app
  @State private var text = ""

  private var state: (text: String, tone: Tone) {
    switch app.setup.keyboard {
    case .missing: ("Not seen yet", .neutral)
    case .added: ("Added, not seen with Full Access yet", .warning)
    case .ready: ("Ready", .success)
    case .old: ("Check that the keyboard is on", .neutral)
    }
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(
        title: "Add the keyboard",
        text: "It checks your text while you type in any app, and has your actions one tap away.")
      VStack(alignment: .leading, spacing: 0) {
        NumberedStep(number: 1, text: "Open the settings of Legato and tap **Keyboards**.").row()
        RowLine()
        NumberedStep(number: 2, text: "Turn on **Legato**.").row()
        RowLine()
        NumberedStep(number: 3, text: "Turn on **Allow Full Access**.").row()
        RowLine()
        NumberedStep(
          number: 4, text: "Here, hold \(Image(systemName: "globe")) on the keyboard and pick **Legato**.",
          spoken: "Here, hold the globe key on the keyboard and pick Legato."
        )
        .row()
        TextField("Try", text: $text, prompt: Text("Type here to try it").foregroundStyle(Theme.tertiary))
          .font(.ui(.body))
          .padding(.horizontal, 14)
          .frame(minHeight: 48)
          .well(radius: Theme.controlRadius)
          .padding([.horizontal, .bottom], 16)
      }
      .card()
      VStack(alignment: .leading, spacing: 10) {
        StateBadge(text: state.text, tone: state.tone)
        if app.setup.keyboard == .missing {
          // A Settings app that was open before the install shows its old page.
          Text("No Keyboards in the settings of Legato? Close the Settings app and open it again.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
        }
      }
      .motion(Motion.fast, value: state.text)
      VStack(alignment: .leading, spacing: 12) {
        CardHeading(title: "Why Full Access")
        Text(
          """
          iOS gives a keyboard no network without it, and warns that the keyboard can send what you type. So here is \
          what Legato sends.
          """
        )
        .foregroundStyle(Theme.secondary)
        fact("checkmark", "The text around your cursor, after a pause, to the model that you picked. To nobody else.")
        fact("xmark", "No passwords, codes, searches or email addresses. Legato has no server and keeps nothing.")
        fact("keyboard", "Without Full Access, the keys, spelling and your own words work. The model does not.")
      }
    }
    .task {
      // The keyboard writes its note while this page is open.
      while !Task.isCancelled {
        app.setup.refresh()
        try? await Task.sleep(for: .seconds(1))
      }
    }
  }

  private func fact(_ symbol: String, _ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      Image(systemName: symbol).font(.ui(.footnote, .medium)).iconColumn(20).foregroundStyle(Theme.tertiary)
        .accessibilityHidden(true)
      Text(text).fixedSize(horizontal: false, vertical: true)
    }
  }
}
