import LegatoKit
import SwiftUI

/// The last texts with their answers. A click brings both back, and a text that was not sent yet waits in the field.
struct RecentList: View {
  let model: PanelModel

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      VStack(spacing: 0) {
        ForEach(model.recent) { work in
          if work !== model.recent.first { Divider().overlay(Theme.border) }
          RecentRow(work: work) { model.show(work) }
        }
      }
      .card()
      HStack(spacing: 8) {
        Text("They are only in memory, until Legato quits.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          .fixedSize(horizontal: false, vertical: true)
        Spacer(minLength: 0)
        Button("Forget them", action: model.forgetRecent)
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
      .padding(.leading, 4)
    }
  }
}

private struct RecentRow: View {
  let work: PanelWork
  let open: () -> Void

  var body: some View {
    let choice = work.question.choice
    Button(action: open) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: choice.symbol).foregroundStyle(choice.tone.color).frame(width: 18)
          .accessibilityLabel(choice.name)
        VStack(alignment: .leading, spacing: 2) {
          Text(PlainText.wordsLine(String(work.text.prefix(300)))).lineLimit(2)
          Text(answer).foregroundStyle(Theme.secondary).lineLimit(2)
        }
        .multilineTextAlignment(.leading)
        .frame(maxWidth: .infinity, alignment: .leading)
      }
      .font(.ui(.callout))
      .padding(.horizontal, 12)
      .padding(.vertical, 9)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
  }

  private var answer: String {
    if work.isUnsent { return "Not sent yet" }
    let answer = work.shownAnswer
    return answer.isEmpty ? "No answer yet" : PlainText.wordsLine(String(answer.prefix(300)))
  }
}
