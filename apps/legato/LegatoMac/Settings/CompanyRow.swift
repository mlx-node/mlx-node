import LegatoKit
import SwiftUI

/// One company: a click picks it, or opens what is still missing. The details have the key, the models and the consent.
struct CompanyRow: View {
  let provider: Provider
  let isOpen: Bool
  let toggle: () -> Void
  /// Asks for the consent, and picks the company after it.
  let ask: () -> Void
  @Environment(DeskModel.self) private var app

  private var isPicked: Bool { app.source == .company(provider) }
  private var state: (text: String, tone: Tone) {
    guard app.keys.has(provider) else { return ("Needs a key", isPicked ? .warning : .neutral) }
    return app.isAllowed(provider) ? ("Key saved", .neutral) : ("Waits for your OK", .warning)
  }

  var body: some View {
    let hasKey = app.keys.has(provider)
    VStack(alignment: .leading, spacing: 0) {
      HStack(spacing: 4) {
        SourceButton(title: provider.name, detail: state.text, tone: state.tone, isPicked: isPicked) {
          if !hasKey { toggle() } else if app.isAllowed(provider) { app.pick(.company(provider)) } else { ask() }
        }
        Button(action: toggle) {
          HStack(spacing: 6) {
            Text(hasKey ? "Details" : "Add a key")
            Image(systemName: "chevron.down").font(.ui(.caption, .medium)).rotationEffect(.degrees(isOpen ? 180 : 0))
          }
        }
        .buttonStyle(.portato(.plain, wide: false, scales: true))
        .accessibilityLabel(hasKey ? "Details of \(provider.name)" : "Add a key of \(provider.name)")
        .accessibilityValue(isOpen ? "Open" : "Closed")
      }
      .padding(.trailing, 6)
      if isOpen {
        CompanyDetails(provider: provider, use: ask).transition(.opacity)
      }
    }
  }
}

private struct CompanyDetails: View {
  let provider: Provider
  let use: () -> Void
  @Environment(DeskModel.self) private var app
  @State private var isChanging = false
  @State private var isConsentOpen = false
  @State private var warning: String?

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      RowLine()
      if app.keys.has(provider), !isChanging {
        SavedKeyRow(provider: provider, warning: $warning) { isChanging = true }
        RowLine()
        ModelMenuRow(title: "Model for answers", provider: provider, path: \.rewrite)
        RowLine()
        ModelMenuRow(
          title: "Model for Check", detail: "It reads each sentence, so a fast model fits.", provider: provider,
          path: \.check)
        RowLine()
        SettingRow(
          title: "What \(provider.company) gets",
          detail: app.isAllowed(provider)
            ? "You allowed it to get the texts that you work on." : "It gets no text before you allow it."
        ) {
          Button(app.isAllowed(provider) ? "Look or change" : "Allow") { isConsentOpen = true }
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
      } else {
        RowDetails {
          KeyForm(provider: provider, cancel: isChanging ? { isChanging = false } : nil) { note in
            warning = note
            // The person wrote the key to use it. A changed key changes nothing else.
            if !isChanging { if app.isAllowed(provider) { app.pick(.company(provider)) } else { use() } }
            isChanging = false
          }
        }
      }
    }
    .motion(Motion.smooth, value: isChanging)
    .motion(Motion.smooth, value: app.keys.has(provider))
    .sheet(isPresented: $isConsentOpen) { ConsentSheet(provider: provider) }
  }
}

/// The key is only read for the test: to read it, macOS can ask for the password of the keychain.
private struct SavedKeyRow: View {
  let provider: Provider
  @Binding var warning: String?
  let change: () -> Void
  @Environment(DeskModel.self) private var app
  @State private var isRemoving = false
  @State private var answer: KeyAnswer?

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      SettingRow(title: "API key", detail: "It is in the keychain of this Mac.") {
        HStack(spacing: 4) {
          AsyncButton(action: test) { Text("Test") }.buttonStyle(.portato(.secondary, wide: false, scales: true))
          Button("Change", action: change).buttonStyle(.portato(.plain, wide: false, scales: true))
          Button("Remove") { isRemoving = true }.buttonStyle(.portato(.plain, wide: false, scales: true))
        }
      }
      Group {
        if case .refused(let words) = answer {
          ProblemLine(text: words)
        } else if let words = answer?.note ?? warning {
          ProblemLine(text: words, tone: .warning)
        } else if answer != nil {
          HStack(spacing: 8) {
            DrawnCheck(size: 18)
            Text("\(provider.name) took the key.").font(.ui(.footnote)).foregroundStyle(Theme.success)
          }
        }
      }
      .padding([.horizontal, .bottom], 14)
      .transition(.opacity)
    }
    .motion(Motion.smooth, value: answer)
    .alert("Remove the key of \(provider.name)?", isPresented: $isRemoving) {
      Button("Remove", role: .destructive) { app.removeKey(of: provider) }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text("Legato forgets it. It still works until you delete it on the website of \(provider.company).")
    }
  }

  private func test() async {
    // The note from the moment of saving is old now.
    (answer, warning) = (nil, nil)
    guard let key = app.keys.read(provider) else {
      return answer = .refused("macOS did not give the key to Legato. Unlock the keychain, or enter the key again.")
    }
    answer = await KeyAnswer.ask(app.engine, about: key, of: provider, isSaved: true)
  }
}

/// Takes a key, looks at its shape while it is typed, and tries it with the company before it is stored.
struct KeyForm: View {
  let provider: Provider
  var cancel: (() -> Void)?
  /// The key is stored. The text says what is still wrong with the account.
  let saved: (String?) -> Void
  @Environment(DeskModel.self) private var app
  @Environment(\.openURL) private var openURL
  @State private var draft = ""
  @State private var isShown = false
  @State private var isTesting = false
  @State private var problem: String?
  @State private var refusals = 0
  @State private var work: Task<Void, Never>?
  @FocusState private var isFocused: Bool

  private var key: String { draft.trimmingCharacters(in: .whitespacesAndNewlines) }
  private var canSave: Bool { provider.canBeKey(key) && !isTesting }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text(
        "A key lets Legato use \(provider.name) on your account. "
          + (provider == .gemini ? "Google has free and paid keys." : "You pay \(provider.company) for what you use.")
      )
      .foregroundStyle(Theme.secondary)
      .fixedSize(horizontal: false, vertical: true)
      field.shake(refusals)
      if let wrong = problem ?? provider.hint(for: key) {
        ProblemLine(text: wrong, tone: problem == nil ? .warning : .danger)
      } else {
        Text("Legato asks \(provider.name) if the key works, then keeps it in the keychain of this Mac.")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          .fixedSize(horizontal: false, vertical: true)
      }
      HStack(spacing: 8) {
        Button(isTesting ? "Checking the key" : "Save the key", action: start)
          .buttonStyle(.portato(wide: false, scales: true))
          .disabled(!canSave)
        if let cancel { Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, wide: false, scales: true)) }
        Spacer(minLength: 0)
        if let page = provider.keyPage {
          Button {
            openURL(page)
          } label: {
            HStack(spacing: 6) {
              Text("Get a key from \(provider.company)")
              Image(systemName: "arrow.up.right").font(.ui(.caption))
            }
          }
          .buttonStyle(.portato(.plain, wide: false, scales: true))
        }
      }
    }
    .motion(Motion.fast, value: problem)
    .motion(Motion.fast, value: isTesting)
    .onChange(of: draft) { problem = nil }
    .onAppear { isFocused = true }
    // A key that the person gave up must not be stored after it.
    .onDisappear { work?.cancel() }
  }

  private var field: some View {
    FieldBox(border: problem == nil ? Theme.borderStrong : Theme.danger) {
      Group {
        if isShown { TextField("API key", text: $draft) } else { SecureField("API key", text: $draft) }
      }
      .font(.code(.callout))
      .privacySensitive()
      .focused($isFocused)
      .onSubmit(start)
      .disabled(isTesting)
      .accessibilityLabel("API key of \(provider.name)")
    } end: {
      IconButton(isShown ? "Hide the key" : "Show the key", icon: isShown ? "eye.slash" : "eye") { isShown.toggle() }
        .foregroundStyle(Theme.secondary)
        .contentTransition(.symbolEffect(.replace))
    }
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
    guard app.keys.write(key, for: provider) else {
      return fail("macOS did not store the key. Unlock the keychain, then try again.")
    }
    draft = ""
    saved(answer.note)
  }

  private func fail(_ text: String) {
    problem = text
    refusals += 1
  }
}
