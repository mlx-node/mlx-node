import AppKit
import LegatoKit
import SwiftUI

/// The window of the settings. ``WindowCenter`` opens it.
enum SettingsWindow {
  static let size = CGSize(width: 860, height: 640)

  static func make(_ app: DeskModel) -> NSWindow {
    let host = NSHostingController(rootView: SettingsView(portato: app.portatoWatch(), draft: app.draft).desk(app))
    // The person decides the size.
    host.sizingOptions = []
    let window = AskingWindow(contentViewController: host)
    window.title = "Legato Settings"
    window.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
    window.titlebarAppearsTransparent = true
    window.titleVisibility = .hidden
    window.setContentSize(size)
    window.contentMinSize = CGSize(width: 760, height: 480)
    window.mayClose = { [weak window] in
      if app.draft.leave(then: { window?.close() }) { return true }
      app.settingsPage = .actions
      return false
    }
    return window
  }
}

/// Asks before it closes over words that are not saved. AppKit asks the window itself when the delegate, which is
/// ``WindowCenter``, has no answer. The red button does not go through `performClose`.
private final class AskingWindow: NSWindow {
  var mayClose: () -> Bool = { true }
  @objc func windowShouldClose(_ sender: NSWindow) -> Bool { mayClose() }
}

struct SettingsView: View {
  let portato: PortatoWatch
  let draft: ActionDraft
  @Environment(DeskModel.self) private var app

  var body: some View {
    let page = app.settingsPage
    HStack(spacing: 0) {
      SettingsSidebar()
      Divider().overlay(Theme.border)
      VStack(spacing: 0) {
        SettingsHeader(page: page)
        ZStack { SettingsContent(page: page).id(page).transition(.page()) }
          .frame(maxWidth: .infinity, maxHeight: .infinity)
      }
      .motion(Motion.fast, value: page)
      .motion(Motion.fast, value: draft.action == nil)
      .background(Theme.background)
    }
    .environment(portato)
    .environment(draft)
    // For the whole window: the sidebar has a sign when no model is ready.
    .task { await portato.follow() }
  }
}

private struct SettingsContent: View {
  let page: SettingsPage

  var body: some View {
    switch page {
    case .model: ModelPage()
    case .compare: ComparePage()
    case .pill: PillPage()
    case .shortcuts: ShortcutsPage()
    case .actions: ActionsPage()
    case .languages: LanguagesPage()
    case .words: WordsPage()
    case .voice: VoicePage()
    case .apps: AppsPage()
    case .permissions: PermissionsPage()
    case .general: GeneralPage()
    }
  }
}

/// The title of the page. While an action is open: the way back, its name and Save.
private struct SettingsHeader: View {
  let page: SettingsPage
  @Environment(DeskModel.self) private var app
  @Environment(ActionDraft.self) private var draft

  var body: some View {
    let action = page == .actions ? draft.action : nil
    HStack(spacing: 8) {
      if action != nil {
        IconButton("Back to the actions", icon: "chevron.backward") { draft.leave() }
          .keyboardShortcut("[", modifiers: .command)
          .padding(.leading, -8)
      }
      SwapText(action.map { $0.name.allSatisfy(\.isWhitespace) ? "New action" : $0.name } ?? page.title)
        .font(.display(.title2))
        .accessibilityAddTraits(.isHeader)
        .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
      if let action {
        Button("Save") { draft.save(in: app) }
          .buttonStyle(.portato(wide: false, scales: true))
          .keyboardShortcut("s", modifiers: .command)
          .disabled(!action.isWhole || !draft.isChanged)
      } else if page == .actions {
        NewActionMenu { draft.begin($0) }
      }
    }
    .frame(minHeight: 34)
    .padding(.horizontal, 32)
    .padding(.top, 8)
    .padding(.bottom, 14)
    .frame(maxWidth: 640)
    .frame(maxWidth: .infinity)
  }
}

private struct SettingsSidebar: View {
  @Environment(DeskModel.self) private var app
  @Environment(ActionDraft.self) private var draft
  @Environment(PortatoWatch.self) private var portato
  @Namespace private var space
  @FocusState private var isFocused: Bool
  @State private var keyboard = KeyboardFocus.shared
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    ScrollView {
      GlideArea(radius: Theme.controlRadius) {
        VStack(alignment: .leading, spacing: 14) {
          ForEach(SettingsPage.groups, id: \.self) { pages in
            VStack(spacing: 1) { ForEach(pages, id: \.self) { page in row(page) } }
          }
        }
      }
      .padding(10)
    }
    .scrollBounceBehavior(.basedOnSize)
    .frame(width: 200)
    .background { Theme.muted.ignoresSafeArea() }
    // The arrow keys go from page to page.
    .focusable(interactions: .activate)
    .focused($isFocused)
    .focusEffectDisabled()
    .onMoveCommand { move($0) }
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Pages")
  }

  private func row(_ page: SettingsPage) -> some View {
    let isPicked = app.settingsPage == page
    return Button {
      go(page)
    } label: {
      HStack(spacing: 10) {
        LegatoIcon(page.symbol).foregroundStyle(isPicked ? Theme.foreground : Theme.secondary)
        Text(page.title)
        Spacer(minLength: 0)
        if let note = note(page) {
          Circle().fill(note.tone.color).frame(width: 6, height: 6).accessibilityLabel(note.words)
        }
      }
      .font(.ui(.callout))
      .padding(.horizontal, 9)
      .frame(minHeight: 32)
      .background {
        if isPicked {
          RoundedRectangle(cornerRadius: Theme.controlRadius, style: .continuous).fill(Theme.picked)
            .matchedGeometryEffect(id: "picked", in: space)
        }
      }
      .contentShape(.rect)
    }
    .buttonStyle(.glide(page, radius: Theme.controlRadius, squeeze: 1))
    .ring(isPicked && isFocused && keyboard.isUsed, radius: Theme.controlRadius)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  /// A page that needs the person.
  private func note(_ page: SettingsPage) -> (words: String, tone: Tone)? {
    switch page {
    case .model where !app.isModelReady(portato): ("Needs attention", .warning)
    case .shortcuts where !app.shortcutProblems.isEmpty: ("A shortcut does not work", .warning)
    case .actions where draft.isChanged: ("Not saved yet", .neutral)
    default: nil
    }
  }

  private func go(_ page: SettingsPage) {
    withAnimation(Motion.pick(Motion.press, reduce: reduce)) { app.settingsPage = page }
  }

  private func move(_ direction: MoveCommandDirection) {
    let pages = SettingsPage.groups.flatMap(\.self)
    guard let index = pages.firstIndex(of: app.settingsPage) else { return }
    switch direction {
    case .up where index > 0: go(pages[index - 1])
    case .down where index + 1 < pages.count: go(pages[index + 1])
    default: break
    }
  }
}
