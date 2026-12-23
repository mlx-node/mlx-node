import PortatoKit
import SwiftUI

/// A view that covers everything else: one of a conversation, or a copy on this device.
enum OpenView: Identifiable {
  case chat(UiChatPage)
  case kept(String)

  var id: String {
    switch self {
    case .chat(let page): Self.id(entry: page.ref.entry, ordinal: page.ref.ordinal)
    case .kept(let id): id
    }
  }

  static func id(entry: Int, ordinal: Int) -> String { "\(entry):\(ordinal)" }
}

/// A view of a conversation as its page. The page reads the store, because the row of the view can go away.
struct UiChatPage {
  let ref: UiFenceRef
  let text: String
  let act: UiAct
  let isStreamed: Bool
}

extension EnvironmentValues {
  /// Where a view and a row of the sidebar grow into their page.
  @Entry var pageSpace: Namespace.ID?
}

struct UiPageView: View {
  let view: OpenView
  let session: HostSession
  let close: () -> Void
  @Environment(Portato.self) private var portato

  var body: some View {
    switch view {
    case .chat(let page): ChatPage(page: page, host: session.host, close: close)
    case .kept(let id): KeptPageView(id: id, pages: portato.pages, close: close)
    }
  }
}

/// It follows the conversation: a value that changes there changes here, and the other way round.
private struct ChatPage: View {
  let page: UiChatPage
  let host: SavedHost
  let close: () -> Void
  @Environment(Portato.self) private var portato
  @State private var arrivals: UiArrivals
  @State private var act: PageAct
  /// It stays on the screen while the page of a view that is gone closes.
  @State private var last: UiFenceState?

  init(page: UiChatPage, host: SavedHost, close: @escaping () -> Void) {
    (self.page, self.host, self.close) = (page, host, close)
    _arrivals = State(initialValue: UiArrivals(isStreamed: page.isStreamed))
    _act = State(initialValue: PageAct(chat: page.act, close: close))
  }

  private var row: UiRow? { page.act.store.ui.row(page.ref.entry) }

  var body: some View {
    let row = row
    let now = row?.fences.first { $0.f == page.ref.ordinal && $0.meta.key == page.ref.key && $0.opensAsPage }
    PageFrame(
      title: (now ?? last)?.pageTitle ?? "", copy: (now ?? last).flatMap(copy), keep: keep, close: close
    ) {
      if let fence = now ?? last {
        UiParts(
          fence: fence, fresh: row?.fresh(page.ref.key) ?? [],
          scope: UiScope(
            fence: page.ref, act: act, arrivals: arrivals, opened: page.act.opened(page.ref.entry, fence)))
        if let problem = row?.problems[page.ref.key] { ProblemLine(text: problem).transition(.opacity) }
      }
    }
    .environment(\.uiSource, page.text)
    .motion(Motion.smooth, value: now?.nodes.count)
    .motion(Motion.smooth, value: row?.problems[page.ref.key])
    .onChange(of: now, initial: true) { _, now in
      if let now { last = now } else { close() }
    }
  }

  private func copy(_ fence: UiFenceState) -> KeptPage? {
    portato.pages.copy(of: fence, conversation: page.act.store.id, host: host)
  }

  private func keep() throws(KeptPages.Failure) {
    guard let fence = page.act.store.ui.agreed(page.ref) ?? last else { return }
    try portato.pages.keep(fence, conversation: page.act.store.id, host: host)
  }
}

/// A copy on this device. It needs no computer and no conversation.
private struct KeptPageView: View {
  let id: String
  let pages: KeptPages
  let close: () -> Void
  @State private var arrivals = UiArrivals()
  @State private var opened = UiOpened()
  @State private var act: CopyAct
  /// It stays on the screen while the page of a removed copy closes.
  @State private var last: KeptPage?

  init(id: String, pages: KeptPages, close: @escaping () -> Void) {
    (self.id, self.pages, self.close) = (id, pages, close)
    let copy = pages.pages.first { $0.id == id }
    _act = State(initialValue: CopyAct(copy: copy, pages: pages))
    _last = State(initialValue: copy)
  }

  var body: some View {
    let now = pages.pages.first { $0.id == id }
    PageFrame(title: (now ?? last)?.title ?? "", copy: now ?? last, close: close) {
      if let copy = now ?? last {
        UiParts(
          fence: copy.fence, fresh: [],
          scope: UiScope(
            fence: UiFenceRef(entry: 0, ordinal: copy.fence.f, key: copy.fence.meta.key ?? ""), act: act,
            arrivals: arrivals, opened: opened))
        if copy.needsChat {
          Text("Sliders, totals and buttons work in the chat.")
            .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
            .padding(.top, 8)
        }
      }
    }
    .onChange(of: now, initial: true) { _, now in
      if let now { last = now } else { close() }
    }
    .onDisappear { pages.save() }
  }
}

/// The page of a view in the chat: a message closes it, so that the person sees the answer.
private final class PageAct: UiActs {
  private let chat: UiAct
  private let close: () -> Void

  init(chat: UiAct, close: @escaping () -> Void) { (self.chat, self.close) = (chat, close) }

  var canSend: Bool { chat.canSend }

  func send(_ text: String, _ event: UiEvent) {
    close()
    chat.goToEnd()
    chat.send(text, event)
  }

  func canSet(_ name: String) -> Bool { chat.canSet(name) }
  func input(_ fence: UiFenceRef, _ name: String, _ value: JSON) { chat.input(fence, name, value) }
}

/// A copy keeps the values of the controls that work without the computer. Nothing sends.
private final class CopyAct: UiActs {
  /// As it was when it opened: what works does not change, and no part reads the values from here.
  private let copy: KeptPage?
  private let pages: KeptPages

  init(copy: KeptPage?, pages: KeptPages) { (self.copy, self.pages) = (copy, pages) }

  var canSend: Bool { false }
  func send(_ text: String, _ event: UiEvent) {}
  func canSet(_ name: String) -> Bool { copy?.canSet(name) == true }
  func input(_ fence: UiFenceRef, _ name: String, _ value: JSON) { if let copy { pages.set(copy.id, name, value) } }
}

/// The bar of a page, and its column.
private struct PageFrame<Content: View>: View {
  let title: String
  /// The copy on this device.
  let copy: KeptPage?
  /// Nil on the page of a copy.
  var keep: (() throws(KeptPages.Failure) -> Void)?
  let close: () -> Void
  @ViewBuilder let content: Content
  @Environment(Portato.self) private var portato
  @State private var problem: String?
  @State private var keeps = 0
  @State private var isKept = false

  private static var device: String { UIDevice.current.model }

  var body: some View {
    NavigationStack {
      ScrollViewReader { reader in
        ScrollView {
          VStack(alignment: .leading, spacing: 12) { content }
            .environment(\.uiPage, reader)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 16)
            .padding(.top, 8)
            .padding(.bottom, 28)
            .readableWidth()
        }
      }
      .scrollDismissesKeyboard(.interactively)
      .background(Theme.background)
      .navigationTitle(PlainText.viewTitle(title))
      .navigationSubtitle(subtitle)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark", action: close) }
        ToolbarItem(placement: .topBarTrailing) { menu }
      }
    }
    .sensoryFeedback(.success, trigger: keeps)
    .accessibilityAction(.escape, close)
    .alert("It did not work", isPresented: Binding(get: { problem != nil }, set: { if !$0 { problem = nil } })) {
      Button("Close", role: .cancel) {}
    } message: {
      Text(problem ?? "")
    }
    .task(id: keeps) {
      guard keeps > 0 else { return }
      try? await Task.sleep(for: .seconds(1.6))
      if !Task.isCancelled { isKept = false }
    }
  }

  private var subtitle: String {
    guard keep == nil, let copy else { return "" }
    return "Kept on \(copy.keptAt.formatted(.dateTime.day().month())) · \(copy.hostName)"
  }

  private var menu: some View {
    Menu {
      if let copy {
        Button("Remove from this \(Self.device)", systemImage: "trash", role: .destructive) { remove(copy) }
      } else if let keep {
        Button("Keep on this \(Self.device)", systemImage: "square.and.arrow.down") {
          do throws(KeptPages.Failure) {
            try keep()
            (isKept, keeps) = (true, keeps + 1)
            AccessibilityNotification.Announcement("Kept on this \(Self.device)").post()
          } catch {
            problem = error.message
          }
        }
      }
    } label: {
      Image(systemName: isKept ? "checkmark" : "ellipsis").contentTransition(.symbolEffect(.replace))
    }
    .accessibilityLabel("More")
  }

  private func remove(_ copy: KeptPage) {
    isKept = false
    if keep == nil { close() }
    portato.pages.remove(copy.id)
  }
}
