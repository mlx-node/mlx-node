import LegatoKit
import SwiftUI

/// The key of one company, its models, and what it gets.
struct KeyPage: View {
  let provider: Provider
  @Environment(AppModel.self) private var app
  @State private var isChanging = false
  @State private var isRemoving = false
  @State private var isConsentOpen = false
  /// The open question is for ``use()``. The page about what the company gets opens it too, and picks nothing.
  @State private var picksAfter = false
  @State private var warning: String?

  private var hasKey: Bool { app.keys.has(provider) }

  var body: some View {
    GroupPage(title: provider.name) {
      if hasKey, !isChanging {
        RowGroup("API key") {
          SideBySide(spacing: 12) {
            Text("•••• \(String(app.keys.read(provider)?.suffix(4) ?? ""))")
              .font(.code(.subheadline)).lineLimit(1)
              .accessibilityLabel("A key is saved")
              .frame(maxWidth: .infinity, alignment: .leading)
            StateBadge(text: "Saved", tone: .success)
          }
          .row()
          RowLine()
          Button("Change the key") { isChanging = true }.buttonStyle(.row).row()
          RowLine()
          Button("Remove the key") { isRemoving = true }.buttonStyle(.row).foregroundStyle(Theme.danger).row()
            .confirmationDialog(
              "Remove the key of \(provider.name)?", isPresented: $isRemoving, titleVisibility: .visible
            ) {
              Button("Remove", role: .destructive) { app.removeKey(of: provider) }
            } message: {
              Text("Legato forgets it. It still works until you delete it on the website of \(provider.company).")
            }
        } note: {
          if let warning { ProblemLine(text: warning, tone: .warning) }
        }
        if app.settings.provider != provider {
          Button("Use \(provider.name)", action: use).buttonStyle(.portato(scales: true))
        }
        ModelChoiceRows(provider: provider)
        RowGroup {
          Button { isConsentOpen = true } label: {
            LinkRow(
              title: "What \(provider.company) gets", value: app.isAllowed(provider) ? "Allowed" : "Not allowed",
              tone: app.isAllowed(provider) ? .neutral : .warning)
          }
          .buttonStyle(.row)
        }
      } else {
        KeyForm(provider: provider, cancel: isChanging ? { isChanging = false } : nil) { note in
          warning = note
          if isChanging { isChanging = false } else { use() }
        }
      }
    }
    .motion(Motion.smooth, value: hasKey && !isChanging)
    .sheet(isPresented: $isConsentOpen, onDismiss: { picksAfter = false }) {
      ConsentPage(provider: provider) { if picksAfter { app.pick(provider) } }
    }
    #if DEBUG
      .onAppear { if Demo.isOn, Demo.screen == "consent" { isConsentOpen = true } }
    #endif
  }

  /// The company is the model from the OK on, and not before: until then the old one goes on.
  private func use() {
    if app.isAllowed(provider) { return app.pick(provider) }
    picksAfter = true
    isConsentOpen = true
  }
}

/// Takes a key, looks at its shape while it is typed, and tries it with the company before it is stored.
struct KeyForm: View {
  let provider: Provider
  var cancel: (() -> Void)?
  /// The key is stored. The text says what is still wrong with the account.
  let saved: (String?) -> Void
  @Environment(AppModel.self) private var app
  @State private var draft = ""
  @State private var isShown = false
  @State private var isTesting = false
  @State private var problem: String?
  @State private var refusals = 0
  @State private var work: Task<Void, Never>?
  @FocusState private var isFocused: Bool
  @Environment(\.scenePhase) private var phase

  private var key: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
  private var canSave: Bool { provider.canBeKey(key) && !isTesting }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      Text(
        "A key lets Legato use \(provider.name) on your account. "
          + (provider == .gemini ? "Google has free and paid keys." : "You pay \(provider.company) for what you use."))
        .foregroundStyle(Theme.secondary)
      if let page = provider.keyPage {
        Link(destination: page) {
          HStack(spacing: 6) {
            Text("Get a key from \(provider.company)")
            Image(systemName: "arrow.up.right").font(.ui(.footnote))
          }
        }
        .buttonStyle(.portato(.secondary, scales: true))
      }
      field.shake(refusals)
      Group {
        if let wrong = problem ?? provider.hint(for: key) {
          ProblemLine(text: wrong, tone: problem == nil ? .warning : .danger)
        } else {
          Text("Legato asks \(provider.name) if the key works, then keeps it in the Keychain of this device.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
      }
      HStack(spacing: 8) {
        if let cancel { Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, scales: true)) }
        Button(action: start) {
          if isTesting {
            HStack(spacing: 8) {
              ProgressView().controlSize(.small)
              Text("Checking the key")
            }
          } else {
            Text("Save the key")
          }
        }
        .buttonStyle(.portato(scales: true))
        .disabled(!canSave)
      }
      .padding(.top, 4)
    }
    .motion(Motion.fast, value: problem)
    .motion(Motion.fast, value: isTesting)
    // The app switcher keeps a picture of the screen.
    .onChange(of: phase) { _, phase in if phase != .active { isShown = false } }
    .onChange(of: draft) { problem = nil }
    // By Cancel, Back or Close: a key that the person gave up must not be stored after it.
    .onDisappear { work?.cancel() }
    .sensoryFeedback(.error, trigger: refusals)
  }

  private var field: some View {
    HStack(spacing: 4) {
      Group {
        if isShown { TextField("API key", text: $draft) } else { SecureField("API key", text: $draft) }
      }
      .font(.code(.subheadline))
      .textInputAutocapitalization(.never)
      .autocorrectionDisabled()
      .privacySensitive()
      .submitLabel(.done)
      .focused($isFocused)
      .onSubmit(start)
      .disabled(isTesting)
      .accessibilityLabel("API key of \(provider.name)")
      if draft.isEmpty {
        PasteButton(payloadType: String.self) { texts in
          guard let text = texts.first else { return }
          Task { @MainActor in draft = text.trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        .buttonBorderShape(.capsule)
        .pasteTint()
        .padding(.trailing, 8)
      } else {
        IconButton(isShown ? "Hide key" : "Show key", icon: isShown ? "eye.slash" : "eye") { isShown.toggle() }
          .foregroundStyle(Theme.secondary)
          .contentTransition(.symbolEffect(.replace))
      }
    }
    .padding(.leading, 16)
    .frame(minHeight: 52)
    .card(radius: Theme.panelRadius, border: problem == nil ? Theme.borderStrong : Theme.danger)
  }

  private func start() { work = Task { await save() } }

  private func save() async {
    guard canSave else { return }
    isTesting = true
    defer { isTesting = false }
    let key = key
    let answer = await KeyAnswer.ask(app.engine, about: key, of: provider)
    guard !Task.isCancelled else { return }
    if case .refused(let words) = answer { return fail(words) }
    guard app.save(key, for: provider) else { return fail("This device could not store the key. Try again.") }
    draft = ""
    saved(answer.note)
  }

  private func fail(_ text: String) {
    problem = text
    refusals += 1
  }
}
