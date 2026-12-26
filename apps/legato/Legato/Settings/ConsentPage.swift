import LegatoKit
import SwiftUI

/// Asks before the first text goes to a company: what is sent, when, and to whom.
struct ConsentPage: View {
  let provider: Provider
  /// Runs after Allow, and after nothing else.
  var allowed: () -> Void = {}
  @Environment(AppModel.self) private var app
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        VStack(alignment: .leading, spacing: 8) {
          Text("May \(provider.company) get your text?").font(.display(.title2)).accessibilityAddTraits(.isHeader)
          Text("\(provider.name) needs the text to check or rewrite it.").foregroundStyle(Theme.secondary)
        }
        .padding(.top, 36)
        VStack(alignment: .leading, spacing: 18) {
          fact(
            "text.alignleft", "What is sent",
            "The text that you check or rewrite, your words to keep, and your rules.")
          fact(
            "clock", "When",
            """
            After a pause while you write in Legato or with its keyboard, and when you tap an action. The keyboard \
            never checks a field for a password, a code, a search or an email address.
            """)
          fact(
            "arrow.up.forward", "To whom",
            "To \(provider.company), straight from this device with your own key. Legato has no server in between.")
          if provider == .gemini {
            fact(
              "exclamationmark.triangle", "With a free key",
              """
              Google can use the texts to improve its products, and people at Google can read them. This is not so \
              with a paid key.
              """,
              tone: .warning)
          }
        }
        if let page = provider.policyPage {
          Link(destination: page) {
            HStack(spacing: 6) {
              Text("What \(provider.company) does with your data").underline()
              Image(systemName: "arrow.up.right").font(.ui(.footnote))
            }
            .frame(minHeight: 44)
          }
          .foregroundStyle(Theme.foreground)
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.horizontal, 24)
      .frame(maxWidth: 560)
      .frame(maxWidth: .infinity)
    }
    .scrollBounceBehavior(.basedOnSize)
    .bottomBar(width: 560) {
      VStack(spacing: 4) {
        Button(app.isAllowed(provider) ? "Keep it allowed" : "Allow") {
          app.allow(provider)
          dismiss()
          allowed()
        }
        .buttonStyle(.portato(scales: true))
        Button(app.isAllowed(provider) ? "Do not allow any more" : "Not now") {
          app.allow(provider, false)
          dismiss()
        }
        .buttonStyle(.portato(.plain, scales: true))
      }
      .padding(.horizontal, 24)
    }
    .font(.ui(.subheadline))
    .foregroundStyle(Theme.foreground)
    .background(Theme.background)
    .presentationDetents([.large])
    .presentationDragIndicator(.visible)
  }

  private func fact(_ symbol: String, _ title: String, _ text: String, tone: Tone = .neutral) -> some View {
    HStack(alignment: .top, spacing: 14) {
      IconTile(systemImage: symbol, tone: tone)
      VStack(alignment: .leading, spacing: 3) {
        Text(title).font(.ui(.body, .medium))
        Text(text).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
      }
    }
    .accessibilityElement(children: .combine)
  }
}
