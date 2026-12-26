import LegatoKit
import SwiftUI

/// Asks before the first text goes to a company: what is sent, when, and to whom.
struct ConsentSheet: View {
  let provider: Provider
  /// Runs after Allow, and after nothing else.
  var allowed: () -> Void = {}
  @Environment(DeskModel.self) private var app
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    let isAllowed = app.isAllowed(provider)
    VStack(alignment: .leading, spacing: 20) {
      VStack(alignment: .leading, spacing: 6) {
        Text("May \(provider.company) get your text?").font(.display(.title2)).accessibilityAddTraits(.isHeader)
        Text("\(provider.name) needs a text to work on it.").foregroundStyle(Theme.secondary)
      }
      ConsentFacts(provider: provider)
      HStack(spacing: 8) {
        Spacer(minLength: 0)
        Button(isAllowed ? "Do not allow any more" : "Not now") {
          app.allow(provider, false)
          dismiss()
        }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
        Button(isAllowed ? "Keep it allowed" : "Allow") {
          if !isAllowed { app.allow(provider) }
          dismiss()
          allowed()
        }
        .buttonStyle(.portato(wide: false, scales: true))
      }
    }
    .padding(24)
    .frame(width: 480, alignment: .leading)
    .font(.ui(.callout))
    .background(Theme.background)
    // Escape changes nothing.
    .onExitCommand { dismiss() }
  }
}

/// What a person must know before they allow it, for the sheet and for the panel.
struct ConsentFacts: View {
  let provider: Provider
  /// For the panel.
  var isSmall = false
  @Environment(\.openURL) private var openURL

  var body: some View {
    VStack(alignment: .leading, spacing: isSmall ? 10 : 14) {
      fact("text.alignleft", "What is sent", "The text, your words to keep, and your rules. Never a picture.")
      fact("clock", "When", when)
      fact(
        "arrow.up.forward", "To whom",
        "To \(provider.company), straight from this Mac with your own key. Legato has no server in between.")
      if provider == .gemini {
        fact(
          "exclamationmark.triangle", "With a free key",
          """
          Google can use the texts to improve its products, and people at Google can read them. This is not so with \
          a paid key.
          """, tone: .warning)
      }
    }
    if let page = provider.policyPage {
      Button { openURL(page) } label: {
        HStack(spacing: 6) {
          Text("What \(provider.company) does with your data").underline()
          Image(systemName: "arrow.up.right").font(.ui(.caption2))
        }
        .font(.ui(isSmall ? .footnote : .callout))
        .frame(minHeight: 22)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityAddTraits(.isLink)
    }
  }

  private var when: String {
    "When you start or compare an action. While the panel is pinned, also with each new selection."
      + (provider == .gemini ? " The natural voice sends the text that it reads." : "")
  }

  private func fact(_ symbol: String, _ title: String, _ text: String, tone: Tone = .neutral) -> some View {
    HStack(alignment: isSmall ? .firstTextBaseline : .top, spacing: isSmall ? 10 : 12) {
      if isSmall {
        Image(systemName: symbol).font(.ui(.footnote)).foregroundStyle(tone.color).frame(width: 18)
          .accessibilityHidden(true)
      } else {
        IconTile(systemImage: symbol, tone: tone)
      }
      VStack(alignment: .leading, spacing: isSmall ? 1 : 2) {
        Text(title).font(.ui(.callout, .medium))
        Text(text).font(.ui(.callout)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
      }
    }
    .accessibilityElement(children: .combine)
  }
}
