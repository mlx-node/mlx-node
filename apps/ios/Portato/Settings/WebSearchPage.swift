import PortatoKit
import SwiftUI

/// The web search sheet of the "+" menu.
struct WebSheet: View {
  let session: HostSession
  @Environment(\.dismiss) private var dismiss
  @State private var detent = PresentationDetent.medium

  var body: some View {
    NavigationStack {
      WebSearchPage(session: session) { detent = .large }
        .toolbar {
          ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
        }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large], selection: $detent)
    .presentationDragIndicator(.visible)
  }
}

/// Which providers Chat and Work use for the web, and their API keys. A key goes to the computer and stays there.
/// The rules are those of the desktop's Web Search page (`pages/providers/provider-card.tsx`). Remove and Check stay
/// on the computer.
struct WebSearchPage: View {
  let session: HostSession
  /// A key form opened: the sheet needs its full height for the keyboard.
  var needsRoom: () -> Void = {}
  @State private var providers: WebProviders?
  @State private var problem: String?
  @State private var changes = 0
  @State private var saves = 0
  @State private var warnings = 0
  /// The provider whose key form is open.
  @State private var entering: String?
  /// The form came from a choice row: a saved key also picks its provider.
  @State private var picksOnSave = false

  private var host: String { session.host.name }

  var body: some View {
    ScrollViewReader { scroll in
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          if let providers { content(providers) } else if problem == nil {
            ProgressView().frame(maxWidth: .infinity).padding(40)
          }
          if let problem { ProblemLine(text: problem) }
          Text(
            "For all Chat and Work conversations on \(host). A key goes to \(host) over the encrypted link and stays there, not on this \(UIDevice.current.model). Remove a key in Portato on \(host)."
          )
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .padding(20)
        .readableWidth()
      }
      .scrollDismissesKeyboard(.interactively)
      .onChange(of: entering) { _, id in
        guard let id else { return }
        withAnimation(Motion.smooth) { scroll.scrollTo(KeyRow.scrollID(id), anchor: .top) }
      }
      // The keyboard comes after the form and takes the lower half: the form goes to the top again.
      .onReceive(NotificationCenter.default.publisher(for: UIResponder.keyboardDidShowNotification)) { _ in
        guard let entering else { return }
        withAnimation(Motion.smooth) { scroll.scrollTo(KeyRow.scrollID(entering), anchor: .top) }
      }
    }
    .background(Theme.surface)
    .navigationTitle("Web search")
    .navigationBarTitleDisplayMode(.inline)
    .sensoryFeedback(.selection, trigger: changes)
    .sensoryFeedback(.success, trigger: saves)
    .sensoryFeedback(.warning, trigger: warnings)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
    .task(id: session.link.isOnline) { await load() }
    // A check that ends without its answer here: a closed sheet, or a lost link.
    .onChange(of: session.keyChecks) { old, new in
      if !old.isSubset(of: new) { Task { await load() } }
    }
  }

  @ViewBuilder private func content(_ providers: WebProviders) -> some View {
    // While a key is checked the page takes no other change, as on the desktop.
    Group { choices(providers) }.disabled(!session.keyChecks.isEmpty)
    if !providers.keyed.isEmpty { keys(providers) }
  }

  @ViewBuilder private func choices(_ providers: WebProviders) -> some View {
    group("Search with") {
      ForEach(providers.searches) { provider in
        pick(provider, in: providers, isPicked: providers.picked == provider.id) { () throws(RemoteError) in
          try await session.setSearch(provider.id)
        }
        Divider().overlay(Theme.border)
      }
      ChoiceRow(title: "Off", isPicked: providers.picked == nil) {
        choose { () throws(RemoteError) in try await session.setSearch(nil) }
      }
    }
    group("Read pages with") {
      if let firecrawl = providers.provider("firecrawl") {
        pick(firecrawl, in: providers, isPicked: providers.usesFirecrawl) { () throws(RemoteError) in
          try await session.setFirecrawl(true)
        }
        Divider().overlay(Theme.border)
      }
      ChoiceRow(title: "Off", isPicked: !providers.usesFirecrawl) {
        choose { () throws(RemoteError) in try await session.setFirecrawl(false) }
      }
    }
  }

  private func keys(_ providers: WebProviders) -> some View {
    group("API keys") {
      if providers.isKeyStoreDown {
        ProblemLine(
          text: "Portato on \(host) cannot reach its key store. Keys cannot be saved now. DuckDuckGo still works.",
          tone: .warning
        )
        .padding(16)
        Divider().overlay(Theme.border)
      }
      ForEach(providers.keyed) { provider in
        if provider.id != providers.keyed.first?.id { Divider().overlay(Theme.border) }
        KeyRow(
          session: session, provider: provider, host: host, isOpen: entering == provider.id, picks: picksOnSave,
          isLocked: providers.isKeyStoreDown || !session.keyChecks.subtracting([provider.id]).isEmpty
        ) {
          if entering == provider.id { close() } else { open(provider.id, picks: false) }
        } saved: { reply in
          saved(reply)
        } refused: { reply in
          self.providers = reply
        } ended: { text in
          problem = text
          close()
        }
        .id(KeyRow.scrollID(provider.id))
      }
    }
  }

  /// A provider with no key opens its key form instead.
  private func pick(
    _ provider: WebProviders.Provider, in providers: WebProviders, isPicked: Bool,
    _ set: @escaping () async throws(RemoteError) -> WebProviders
  ) -> some View {
    let lacksKey = provider.needsKey && !provider.isConfigured
    let canAdd = lacksKey && !providers.isKeyStoreDown
    let detail: String? =
      !provider.needsKey ? "No API key needed" : canAdd ? "Add a key to use it" : lacksKey ? "No key" : nil
    return ChoiceRow(title: WebWords.name(provider.id), detail: detail, isPicked: isPicked) {
      if lacksKey { open(provider.id, picks: true) } else { choose(set) }
    }
    .disabled(lacksKey && !canAdd)
    .opacity(lacksKey && !canAdd ? 0.5 : 1)
  }

  private func group(_ title: String, @ViewBuilder _ rows: () -> some View) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      VStack(spacing: 0) { rows() }.card(radius: Theme.panelRadius)
    }
  }

  private func open(_ id: String, picks: Bool) {
    needsRoom()
    picksOnSave = picks
    withAnimation(Motion.smooth) { entering = id }
  }

  private func close() {
    withAnimation(Motion.smooth) { entering = nil }
  }

  private func choose(_ set: @escaping () async throws(RemoteError) -> WebProviders) {
    Task {
      await act(set)
      changes += 1
    }
  }

  private func saved(_ reply: KeySave) {
    providers = reply.providers
    problem = nil
    if reply.check == .ok { saves += 1 } else { warnings += 1 }
    close()
  }

  private func load() async {
    await act { () throws(RemoteError) in try await session.webProviders() }
  }

  private func act(_ read: () async throws(RemoteError) -> WebProviders) async {
    do throws(RemoteError) {
      providers = try await read()
      problem = nil
    } catch {
      problem = error.message
    }
  }
}

/// One provider that takes a key: its state, and the form for a new key.
private struct KeyRow: View {
  let session: HostSession
  let provider: WebProviders.Provider
  let host: String
  let isOpen: Bool
  /// The form came from a choice row: the saved key also picks its provider.
  let picks: Bool
  let isLocked: Bool
  let toggle: () -> Void
  let saved: (KeySave) -> Void
  /// The key was not saved. The computer's state comes with the answer.
  let refused: (WebProviders) -> Void
  /// The save ended in a state that only the list can tell: the form closes, with this text on the page.
  let ended: (String) -> Void

  @State private var draft = ""
  @State private var isShown = false
  @State private var error: String?
  @State private var rejections = 0
  @FocusState private var isFocused: Bool
  @Environment(\.scenePhase) private var phase

  /// The choice rows above have the provider's own id.
  static func scrollID(_ provider: String) -> String { "key-\(provider)" }

  private var name: String { WebWords.name(provider.id) }
  private var canOpen: Bool { !provider.isLinked && !isLocked }
  private var key: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
  /// Also a check that began on a page closed since.
  private var isSaving: Bool { session.keyChecks.contains(provider.id) }
  /// The key store of the computer is down, or another key is checked.
  private var canSave: Bool { !key.isEmpty && !isSaving && !isLocked }

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      Button(action: toggle) { heading }
        .buttonStyle(.row)
        .disabled(!canOpen || isSaving)
        .accessibilityHint(canOpen ? (isOpen ? "Closes the key form" : "Opens the key form") : "")
      if isOpen { form.transition(.rise) }
    }
    .motion(Motion.smooth, value: isOpen)
    // The app switcher keeps a picture of the screen: a shown key goes back to dots first.
    .onChange(of: phase) { _, phase in if phase != .active { isShown = false } }
    .onChange(of: isOpen) { _, isOpen in
      if isOpen {
        isFocused = true
      } else {
        draft = ""
        error = nil
        isShown = false
      }
    }
  }

  private var heading: some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      Image("Brands/\(provider.id)").resizable().scaledToFit().frame(width: 20, height: 20)
        .foregroundStyle(Theme.secondary)
        .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
        .accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 2) {
        Text(name).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.foreground)
        line.font(.ui(.footnote)).fixedSize(horizontal: false, vertical: true)
      }
      Spacer(minLength: 8)
      trailing
    }
    .multilineTextAlignment(.leading)
    .padding(.horizontal, 16)
    .padding(.vertical, 12)
    .frame(minHeight: 48)
    .contentShape(.rect)
  }

  @ViewBuilder private var line: some View {
    if provider.isLinked {
      Text("From 1Password. Change it in Portato on \(host).").foregroundStyle(Theme.secondary)
    } else if !provider.isConfigured {
      Text(WebWords.role(provider.id)).foregroundStyle(Theme.secondary)
    } else {
      switch provider.check {
      case .ok:
        if let date = provider.checkedAt {
          Text("Checked \(date, format: .relative(presentation: .named))").foregroundStyle(Theme.secondary)
        } else {
          Text("Key saved").foregroundStyle(Theme.secondary)
        }
      case .rejected: Text("\(name) rejected the key.").foregroundStyle(Theme.danger)
      case .noCredit: Text("The \(name) account has no credit.").foregroundStyle(Theme.warning)
      case .unverified, nil: Text("Saved. No connection to \(name).").foregroundStyle(Theme.secondary)
      }
    }
  }

  @ViewBuilder private var trailing: some View {
    Group {
      if isSaving {
        StateBadge(text: "Checking…", isLive: true)
      } else if provider.isLinked {
        StateBadge(text: "From 1Password")
      } else if !provider.isConfigured {
        if isOpen {
          StateBadge(text: "No key", isOutlined: true)
        } else {
          Label("Add key", systemImage: "plus").font(.ui(.footnote, .medium))
            .foregroundStyle(canOpen ? Theme.foreground : Theme.tertiary)
        }
      } else {
        badge
      }
    }
    .contentTransition(.opacity)
    .motion(Motion.smooth, value: "\(isSaving)\(provider.check?.rawValue ?? "")\(provider.isConfigured)\(isOpen)")
  }

  private var badge: StateBadge {
    switch provider.check {
    case .ok: StateBadge(text: "Valid", tone: .success)
    case .rejected: StateBadge(text: "Rejected", tone: .danger)
    case .noCredit: StateBadge(text: "No credit", tone: .warning)
    case .unverified, nil: StateBadge(text: "Not checked", tone: .warning)
    }
  }

  private var help: String {
    if provider.isConfigured { return "The current key stays if \(name) rejects the new one." }
    if provider.id == "brave" { return "Saving checks the key with one billed search request, about $0.005." }
    return "Saving checks the key with \(name)."
  }

  private var form: some View {
    VStack(alignment: .leading, spacing: 10) {
      HStack(spacing: 8) {
        field.shake(rejections)
        PasteButton(payloadType: String.self) { texts in
          guard let text = texts.first else { return }
          Task { @MainActor in
            draft = text.trimmingCharacters(in: .whitespacesAndNewlines)
            error = nil
          }
        }
        .labelStyle(.iconOnly)
        .buttonBorderShape(.roundedRectangle(radius: Theme.wellRadius))
        .disabled(isSaving)
      }
      if let error {
        ProblemLine(text: error).transition(.rise)
      } else {
        Text(help).font(.ui(.footnote)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
      }
      HStack(spacing: 8) {
        Button("Cancel", action: toggle).buttonStyle(.portato(.secondary)).disabled(isSaving)
        Button {
          Task { await save() }
        } label: {
          if isSaving {
            HStack(spacing: 8) {
              ProgressView().controlSize(.small)
              Text("Checking…")
            }
          } else {
            Text("Save")
          }
        }
        .buttonStyle(.portato(.primary))
        .disabled(!canSave)
        .accessibilityLabel(isSaving ? "Checking the \(name) key" : "Save the \(name) key")
      }
      if let page = WebWords.keyPage(provider.id) {
        Link(destination: page) {
          HStack(spacing: 4) {
            Text("Get a key from \(name)").underline()
            Image(systemName: "arrow.up.right").font(.ui(.caption))
          }
          .font(.ui(.footnote))
          .foregroundStyle(Theme.accentStrong)
          .frame(minHeight: 44)
        }
      }
    }
    .padding(.horizontal, 16)
    .padding(.bottom, 8)
    .motion(Motion.smooth, value: error)
  }

  private var field: some View {
    HStack(spacing: 4) {
      Group {
        if isShown {
          TextField("Paste your \(name) API key", text: $draft)
        } else {
          SecureField("Paste your \(name) API key", text: $draft)
        }
      }
      .font(.code(.subheadline))
      .textInputAutocapitalization(.never)
      .autocorrectionDisabled()
      .privacySensitive()
      .submitLabel(.done)
      .focused($isFocused)
      .onSubmit { Task { await save() } }
      .onChange(of: draft) { _, text in if !text.isEmpty, error != nil { error = nil } }
      .disabled(isSaving)
      .accessibilityLabel("\(name) API key")
      IconButton(isShown ? "Hide key" : "Show key", icon: isShown ? "eye.slash" : "eye") { isShown.toggle() }
        .foregroundStyle(Theme.secondary)
        .contentTransition(.symbolEffect(.replace))
    }
    .padding(.leading, 12)
    .frame(minHeight: 44)
    .well()
    .overlay {
      RoundedRectangle(cornerRadius: Theme.wellRadius, style: .continuous)
        .strokeBorder(error == nil ? Color.clear : Theme.danger, lineWidth: 1)
    }
  }

  private func save() async {
    guard canSave else { return }
    do throws(RemoteError) {
      let reply = try await session.saveKey(key, for: provider, picks: picks)
      if reply.isSaved {
        saved(reply)
      } else {
        refused(reply.providers)
        fail(
          provider.isConfigured
            ? "\(name) rejected this key. It was not saved. The earlier key is still in use."
            : "\(name) rejected this key. It was not saved.")
      }
    } catch {
      // The computer can have kept the key, or cannot keep keys now. The form closes: a second Save would check the key
      // again, and Brave bills each check.
      switch error {
      case .unknownOutcome, .timeout:
        ended(
          "The answer from \(host) was lost during the \(name) check. The key may be saved. The list shows it when the check ends."
        )
      case .refused(let message, let code, _, _) where code == "E_UNAVAILABLE" || code == "E_INTERNAL":
        ended(message)
      default:
        fail(error.message)
      }
    }
  }

  private func fail(_ text: String) {
    error = text
    rejections += 1
  }
}

/// The desktop's words for each provider (`lib/providers-strings.ts`, `lib/providers-view.ts`).
enum WebWords {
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

  static func role(_ provider: String) -> String {
    switch provider {
    case "exa", "deepseek": "Search and page text"
    case "brave": "Search and page excerpts"
    case "firecrawl": "Reads full pages"
    default: "Search"
    }
  }

  static func keyPage(_ provider: String) -> URL? {
    switch provider {
    case "exa": URL(string: "https://dashboard.exa.ai/api-keys")
    case "deepseek": URL(string: "https://platform.deepseek.com/api_keys")
    case "brave": URL(string: "https://api-dashboard.search.brave.com/app/keys")
    case "firecrawl": URL(string: "https://www.firecrawl.dev/app/api-keys")
    default: nil
    }
  }
}
