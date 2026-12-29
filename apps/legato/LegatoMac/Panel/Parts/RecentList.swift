import LegatoKit
import SwiftUI

/// The last texts with their answers. A click brings both back, and a text that was not sent yet waits in the field.
struct RecentList: View {
  let model: PanelModel

  var body: some View {
    GlideArea(radius: 12) {
      VStack(spacing: 0) {
        ForEach(model.recent) { work in
          if work !== model.recent.first { Hairline().padding(.horizontal, 10).padding(.vertical, 1) }
          RecentRow(work: work) { model.show(work) }
        }
      }
    }
    .padding(8)
  }
}

struct RecentFoot: View {
  let model: PanelModel

  var body: some View {
    VStack(spacing: 0) {
      Hairline()
      HStack(spacing: 8) {
        Text("They are only in memory, until Legato quits.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          .fixedSize(horizontal: false, vertical: true)
        Spacer(minLength: 0)
        Button("Forget them", action: model.forgetRecent)
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
      .padding(.leading, 10)
      .padding(8)
    }
  }
}

private struct RecentRow: View {
  let work: PanelWork
  let open: () -> Void

  var body: some View {
    let choice = work.question.choice
    let text = PlainText.wordsLine(String(work.text.prefix(300)))
    Button(action: open) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        LegatoIcon(choice.symbol).foregroundStyle(choice.tone.color)
        VStack(alignment: .leading, spacing: 2) {
          Text(text).lineLimit(2)
          Text(answer).foregroundStyle(Theme.secondary).lineLimit(2)
        }
        .multilineTextAlignment(.leading)
        .frame(maxWidth: .infinity, alignment: .leading)
      }
      .font(.ui(.callout))
      .padding(.horizontal, 10)
      .padding(.vertical, 9)
    }
    .buttonStyle(.glide(ObjectIdentifier(work), radius: 12, squeeze: 1))
    .accessibilityLabel("\(choice.name), \(text), \(answer)")
  }

  private var answer: String {
    if work.isUnsent { return "Not sent yet" }
    let answer = work.shownAnswer
    return answer.isEmpty ? "No answer yet" : PlainText.wordsLine(String(answer.prefix(300)))
  }
}
