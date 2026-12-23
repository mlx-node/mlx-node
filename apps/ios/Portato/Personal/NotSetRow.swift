import PortatoKit
import SwiftUI

/// The person asked for a reminder or a note, and the answer made none. The words are theirs, so no model is needed.
struct NotSetRow: View {
  let notSet: PersonalState.NotSet
  let setReminder: () -> Void
  let saveNote: () async -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      VStack(alignment: .leading, spacing: 2) {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          Image(systemName: "exclamationmark.triangle").foregroundStyle(Theme.warning).accessibilityHidden(true)
          Text("Nothing was set").font(.ui(.subheadline, .medium))
        }
        Text("“\(PlainText.cutMiddle(PlainText.wordsLine(notSet.text), to: 160))”").font(.ui(.footnote))
          .foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
      }
      Group {
        switch notSet.wish {
        case .reminder: Button("Set a reminder", action: setReminder)
        case .note: AsyncButton("Save a note", action: saveNote)
        }
      }
      .buttonStyle(.portato(.secondary, wide: false))
    }
    .padding(14)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .contain)
  }
}
