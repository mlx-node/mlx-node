import LegatoKit
import SwiftUI

/// The two places where the model can run, side by side in rank.
struct ModelStep: View {
  @Environment(AppModel.self) private var app
  @State private var isPairing = false
  @State private var isKeyOpen = false

  private var provider: Provider? { app.isModelReady ? app.settings.provider : nil }

  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      LegatoMark(side: 56).padding(.leading, -5)
      SetupTitle(
        title: "Where does the model run?",
        text: """
          Legato finds mistakes and rewrites your text. A language model does the work, and you pick where it runs.
          """)
      VStack(spacing: 12) {
        SourceCard(
          symbol: "laptopcomputer", title: "Use my computer",
          text: "Free and private. Needs the Portato app on a Mac or Spark.",
          state: provider == .portato ? app.host?.name ?? "Connected" : nil
        ) { isPairing = true }
        SourceCard(
          symbol: "key", title: "Use an API key", text: "For Claude, OpenAI or Gemini. You pay them for what you use.",
          state: provider.flatMap { $0.needsKey ? $0.name : nil }
        ) { isKeyOpen = true }
      }
      Text("Without a model, Legato only finds spelling mistakes.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
    .sheet(isPresented: $isPairing) { PairSheet(vault: app.vault, paired: app.paired) }
    .sheet(isPresented: $isKeyOpen) { KeySheet() }
  }
}

private struct SourceCard: View {
  let symbol: String
  let title: String
  let text: String
  /// The name of what is connected.
  let state: String?
  let open: () -> Void

  var body: some View {
    Button(action: open) {
      HStack(alignment: .top, spacing: 14) {
        IconTile(systemImage: symbol)
        VStack(alignment: .leading, spacing: 4) {
          Text(title).font(.ui(.body, .medium)).foregroundStyle(Theme.foreground)
          Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
          if let state { StateBadge(text: state, tone: .success).padding(.top, 6) }
        }
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .padding(18)
      .card(border: state == nil ? Theme.border : Theme.foreground)
      .contentShape(.rect(cornerRadius: Theme.cardRadius))
    }
    .buttonStyle(.press)
  }
}

/// Picks a company and takes its key. It closes when the model is ready.
private struct KeySheet: View {
  @Environment(AppModel.self) private var app
  @Environment(\.dismiss) private var dismiss

  private func state(_ provider: Provider) -> String? {
    if app.keys.has(provider) { return "Key saved" }
    return provider.company == provider.name ? nil : provider.company
  }

  var body: some View {
    NavigationStack {
      GroupPage(title: "Use an API key") {
        Text("A key is a long password that lets an app use a model on your account. Pick the company.")
          .foregroundStyle(Theme.secondary)
        RowGroup {
          ForEach(Provider.allCases.filter(\.needsKey)) { provider in
            if provider != .claude { RowLine() }
            NavigationLink(value: provider) {
              LinkRow(title: provider.name, value: state(provider))
            }
            .buttonStyle(.row)
          }
        }
      }
      .navigationDestination(for: Provider.self) { KeyPage(provider: $0) }
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDragIndicator(.visible)
    // Another model can be ready since before.
    .onChange(of: app.isModelReady ? app.settings.provider : nil) { _, now in if now != nil { dismiss() } }
  }
}
