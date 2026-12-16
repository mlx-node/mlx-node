import PortatoKit
import SwiftUI

/// The web search and Gmail rows of the "+" menu. They are settings of the host, for all conversations.
struct HostToolsMenu: View {
  let session: HostSession
  let mode: ChatMode
  let openWeb: () -> Void
  let failed: (String) -> Void

  var body: some View {
    Button(action: openWeb) {
      Label("Web search", systemImage: "globe")
      Text(session.state?.web?.picked.map(WebSheet.name) ?? "Off")
    }
    gmail
  }

  private func act(_ action: @escaping () async throws(RemoteError) -> Void) {
    Task {
      do throws(RemoteError) { try await action() } catch { failed(error.message) }
    }
  }

  @ViewBuilder private var gmail: some View {
    let accounts = session.state?.gmail?.accounts ?? []
    let able = accounts.filter { $0.isConnected && $0.canRead }
    Toggle(
      isOn: Binding(get: { able.contains { $0.isOn(mode) } }) { isOn in
        act { () throws(RemoteError) in try await session.setGmail(isOn, in: mode) }
      }
    ) {
      Label("Gmail", systemImage: "envelope")
      if accounts.isEmpty {
        Text("Not connected. Connect it on the computer.")
      } else if !accounts.contains(where: \.isConnected) {
        Text("Access ended. Connect again on the computer.")
      } else if able.isEmpty {
        Text("No read access")
      } else {
        Text(able.count == 1 ? able[0].email : "\(able.count) accounts")
      }
    }
    .disabled(able.isEmpty)
  }
}

/// Which providers Chat and Work use for the web.
struct WebSheet: View {
  let session: HostSession
  @Environment(\.dismiss) private var dismiss
  @State private var providers: WebProviders?
  @State private var problem: String?
  @State private var changes = 0

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if let providers { content(providers) } else if problem == nil {
            ProgressView().frame(maxWidth: .infinity).padding(40)
          }
          if let problem { ProblemLine(text: problem) }
          Text("For all Chat and Work conversations on \(session.host.name). Keys are added on the computer.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .padding(20)
      }
      .background(Theme.surface)
      .navigationTitle("Web search")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.selection, trigger: changes)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
    .task { await act { () throws(RemoteError) in try await session.webProviders() } }
  }

  @ViewBuilder private func content(_ providers: WebProviders) -> some View {
    group("Search with") {
      ForEach(providers.searches) { provider in
        row(Self.name(provider.id), provider.isConfigured, providers.picked == provider.id) {
          () throws(RemoteError) in try await session.setSearch(provider.id)
        }
        Divider().overlay(Theme.border)
      }
      row("Off", true, providers.picked == nil) { () throws(RemoteError) in try await session.setSearch(nil) }
    }
    group("Read pages with") {
      row("Firecrawl", providers.canFirecrawl, providers.usesFirecrawl) { () throws(RemoteError) in
        try await session.setFirecrawl(true)
      }
      Divider().overlay(Theme.border)
      row("Off", true, !providers.usesFirecrawl) { () throws(RemoteError) in try await session.setFirecrawl(false) }
    }
  }

  private func group(_ title: String, @ViewBuilder _ rows: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      VStack(spacing: 0) { rows() }.card(radius: Theme.panelRadius)
    }
  }

  private func row(
    _ name: String, _ hasKey: Bool, _ isPicked: Bool,
    _ set: @escaping () async throws(RemoteError) -> WebProviders
  ) -> some View {
    ChoiceRow(title: name, detail: hasKey ? nil : "No key", isPicked: isPicked) {
      Task {
        await act(set)
        changes += 1
      }
    }
    .disabled(!hasKey)
    .opacity(hasKey ? 1 : 0.5)
  }

  private func act(_ read: () async throws(RemoteError) -> WebProviders) async {
    do throws(RemoteError) {
      providers = try await read()
      problem = nil
    } catch {
      problem = error.message
    }
  }

  static func name(_ provider: String) -> String {
    switch provider {
    case "duckduckgo": "DuckDuckGo"
    case "exa": "Exa"
    case "deepseek": "DeepSeek"
    case "brave": "Brave"
    case "firecrawl": "Firecrawl"
    default: PlainText.oneLine(provider)
    }
  }
}

extension FolderCheck {
  /// Why the host does not take the folder.
  static func sentence(_ problem: String, _ name: String) -> String {
    switch problem {
    case "missing": "\(name) does not exist any more."
    case "not-directory": "\(name) is not a folder."
    case "unreadable": "\(name) cannot be read."
    case "root": "The top of the disk cannot be attached. Choose a folder inside it."
    case "home": "Your home folder cannot be attached. Choose a folder inside it."
    case "app-data": "\(name) holds app or agent data."
    default: "\(name) cannot be attached."
    }
  }
}

/// A file, a PDF or a folder that goes with the message. Pictures have their own thumbnail.
struct AttachmentChip: View {
  let attachment: Attachment
  let remove: () -> Void

  private var words: (icon: String, name: String, detail: String) {
    switch attachment.body {
    case .image: ("photo", "Picture", "")
    case .text(let name, let text): ("doc.text", name, Formats.bytes(Double(text.utf8.count)))
    case .pdf(let name, let pages): ("doc.richtext", name, Formats.counted(pages.count, "page", "pages"))
    case .folder(let name, let path): ("folder", name, path)
    }
  }

  var body: some View {
    HStack(spacing: 8) {
      Image(systemName: words.icon).foregroundStyle(Theme.secondary).accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 1) {
        Text(PlainText.oneLine(words.name)).font(.ui(.footnote, .medium)).lineLimit(1)
        Text(PlainText.oneLine(words.detail)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          .lineLimit(1).truncationMode(.head)
      }
      .frame(maxWidth: 160, alignment: .leading)
      Button(action: remove) {
        Image(systemName: "xmark").font(.ui(.caption, .medium)).foregroundStyle(Theme.secondary)
          .frame(width: 36, height: 44).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityLabel("Remove \(PlainText.oneLine(words.name))")
    }
    .padding(.leading, 12)
    .frame(height: 64)
    .background(Theme.muted, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
  }
}
