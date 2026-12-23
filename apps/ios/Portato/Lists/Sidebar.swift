import PortatoKit
import SwiftUI

/// Personal, Chat, Work, Images and Engine, the conversations of the picked mode, and the way to a new one.
struct Sidebar: View {
  let session: HostSession
  @Environment(Navigator.self) private var navigator
  @Environment(Portato.self) private var portato
  @Environment(\.pageSpace) private var pageSpace
  @State private var query = ""
  @State private var isSearching = false
  @State private var edit = ConversationEdit()
  /// The folders that show every row.
  @State private var unfolded: Set<ConversationGroup.Kind> = []
  @State private var showsAllPages = false
  @AccessibilityFocusState private var focusedPage: String?
  @FocusState private var isTyping: Bool
  @Namespace private var space

  private var mode: ChatMode { navigator.mode }

  var body: some View {
    ScrollView {
      // One stack each: a lazy stack uses a row again for the same conversation, with its old text.
      ZStack(alignment: .top) {
        if isSearching {
          LazyVStack(alignment: .leading, spacing: 0) { results }.transition(.swap)
        } else {
          LazyVStack(alignment: .leading, spacing: 0) {
            areas
            pages.padding(.top, 8)
            list.padding(.top, 8)
          }
          .transition(.swap)
        }
      }
      .padding(.horizontal, 14)
      .padding(.top, 14)
      .padding(.bottom, 28)
    }
    .scrollIndicators(.hidden)
    .scrollDismissesKeyboard(.interactively)
    .refreshable { await session.refreshLists() }
    .mask { EndFade() }
    .safeAreaInset(edge: .bottom, spacing: 0) { bar }
    .motion(Motion.smooth, value: mode)
    .motion(Motion.smooth, value: isSearching)
    .motion(Motion.smooth, value: unfolded)
    .motion(Motion.smooth, value: showsAllPages)
    .motion(Motion.smooth, value: portato.pages.pages.map(\.id))
    .conversationEdit($edit, session: session) { gone in
      if navigator.page(gone.mode) == .conversation(gone.id) { navigator.open(.new, in: gone.mode) }
    }
    .onChange(of: navigator.isSidebarOpen) { _, isOpen in if !isOpen { isTyping = false } }
    .onChange(of: navigator.openView?.id) { old, new in if new == nil { focusedPage = old } }
    .task(id: navigator.isSidebarOpen) {
      // The rows change only after the sidebar is gone.
      guard !navigator.isSidebarOpen, isSearching else { return }
      try? await Task.sleep(for: .seconds(0.7))
      if !Task.isCancelled { endSearch() }
    }
    #if DEBUG
      .onAppear { if Demo.screen == "sidebar-search" { (isSearching, query) = (true, "re") } }
    #endif
  }

  private func endSearch() { (isSearching, query, isTyping) = (false, "", false) }

  // MARK: Areas

  private var areas: some View {
    VStack(spacing: 4) {
      area(.personal, "Personal", "sparkles", count: session.personal.needs, isNew: session.personal.hasNews)
      area(.mode(.chat), "Chat", "bubble.left", count: session.waitingCount(.chat))
      area(.mode(.work), "Work", "hammer", count: session.waitingCount(.work))
      area(.images, "Images", "photo.on.rectangle", count: 0, isLive: isDrawing)
      area(.engine, "Engine", "cpu", count: 0)
    }
    .frame(maxWidth: 270)
    .motion(Motion.snappy, value: navigator.area)
    .sensoryFeedback(.selection, trigger: navigator.area)
  }

  private var isDrawing: Bool { session.link.isOnline && session.images.state?.jobs.isEmpty == false }

  private func area(
    _ area: Navigator.Area, _ title: String, _ icon: String, count: Int, isLive: Bool = false,
    isNew: Bool = false
  ) -> some View {
    let isPicked = navigator.area == area
    return Button {
      // The list of the other mode comes in the open sidebar. A second tap goes to the page.
      if isPicked || ![.mode(.chat), .mode(.work)].contains(area) { navigator.isSidebarOpen = false }
      if isPicked, area == .images { session.images.open(nil) }
      navigator.pick(area)
    } label: {
      HStack(spacing: 14) {
        Image(systemName: icon).font(.ui(.title3)).iconColumn(26)
        Text(title).font(.ui(.title3, .medium)).tracking(-0.2)
        Spacer(minLength: 8)
        if count > 0 {
          Text("\(count)").font(.ui(.caption, .medium)).monospacedDigit().foregroundStyle(Theme.background)
            .padding(.horizontal, 6).frame(minWidth: 20, minHeight: 20)
            .background(Theme.warning, in: .capsule)
            .accessibilityLabel("\(count) \(count == 1 ? "needs" : "need") you")
        } else if isNew {
          Circle().fill(Theme.accentStrong).frame(width: 8, height: 8).accessibilityLabel("New message")
        }
        if isLive {
          Circle().fill(Theme.info).frame(width: 8, height: 8).pulse(true).accessibilityLabel("Drawing")
        }
      }
      .padding(.horizontal, 14)
      .frame(minHeight: 48)
      .background {
        if isPicked {
          RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Theme.picked)
            .matchedGeometryEffect(id: "area", in: space)
        }
      }
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }

  // MARK: Pages

  /// The copies on this device. They are there without a computer too.
  @ViewBuilder private var pages: some View {
    let all = portato.pages.pages, few = 3
    if !all.isEmpty {
      heading("Pages").padding(.top, 6)
      ForEach(showsAllPages ? all : Array(all.prefix(few))) { row($0) }
      if all.count > few { more(all.count, isAll: showsAllPages) { showsAllPages.toggle() } }
    }
  }

  private func row(_ page: KeptPage) -> some View {
    KeptPageRow(page: page) { navigator.openView = .kept(page.id) }
      .contextMenu {
        Button("Remove from this \(UIDevice.current.model)", systemImage: "trash", role: .destructive) {
          portato.pages.remove(page.id)
        }
      } preview: {
        RowPreview(title: page.title)
      }
      .matchedTransitionSource(id: page.id, in: pageSpace ?? space)
      .accessibilityFocused($focusedPage, equals: page.id)
  }

  private func heading(_ text: String) -> some View {
    Text(text)
      .font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
      .padding(.horizontal, 14).frame(minHeight: 40)
      .accessibilityAddTraits(.isHeader)
  }

  // MARK: List

  @ViewBuilder private var list: some View {
    if let all = session.conversations(mode) {
      let active = session.state?.active ?? [:]
      let groups = ConversationGroup.make(all, mode: mode, waiting: Set(active.values.filter(\.waiting).map(\.id)))
      ForEach(groups) { group in
        let shown = rows(of: group, active: active)
        header(group)
        // The stack uses a row again for a conversation that changes its section, with its old marks.
        ForEach(shown) { item in row(item).id(RowID(kind: group.kind, conversation: item.id)) }
        if case .folder = group.kind, group.items.count > 5 {
          let isAll = unfolded.contains(group.kind)
          more(group.items.count, isAll: isAll) {
            if isAll { unfolded.remove(group.kind) } else { unfolded.insert(group.kind) }
          }
        }
      }
      .id(mode)
      .transition(.swap)
      if all.isEmpty {
        Text(
          mode == .chat
            ? "Your chats appear here." : "Your work appears here, by folder."
        )
        .font(.ui(.subheadline)).foregroundStyle(Theme.secondary).padding(14)
      }
      if let error = session.listError { ProblemLine(text: error.message).padding(14) }
    } else if let error = session.listError, session.link.isOnline {
      VStack(alignment: .leading, spacing: 12) {
        ProblemLine(text: error.message)
        AsyncButton("Try again") { await session.refreshLists() }.buttonStyle(.portato(.secondary, wide: false))
      }
      .padding(14)
    } else {
      VStack(alignment: .leading, spacing: 0) {
        ForEach(0..<6, id: \.self) { index in
          Text(index.isMultiple(of: 2) ? "A conversation with a title" : "A short title").frame(minHeight: 44)
        }
      }
      .redacted(reason: .placeholder)
      .shimmer()
      .padding(14)
      .accessibilityElement(children: .ignore)
      .accessibilityLabel("Loading conversations")
    }
  }

  private struct RowID: Hashable {
    let kind: ConversationGroup.Kind
    let conversation: String
  }

  private func rows(of group: ConversationGroup, active: [String: HostState.Active]) -> [Conversation] {
    guard case .folder = group.kind, !unfolded.contains(group.kind) else { return group.items }
    var keep = Set(active.values.filter(\.busy).map(\.id))
    if case .conversation(let id) = navigator.page(mode) { keep.insert(id) }
    return group.shown(keep: keep)
  }

  private func header(_ group: ConversationGroup) -> some View {
    HStack(spacing: 8) {
      if case .folder = group.kind { Image(systemName: "folder").font(.ui(.footnote)).accessibilityHidden(true) }
      Text(title(group)).lineLimit(1)
      if let hint = group.hint {
        Text(PlainText.oneLine(hint)).font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          .lineLimit(1).truncationMode(.head)
      }
      Spacer(minLength: 0)
      if case .folder(let path) = group.kind {
        IconButton("New work in \(title(group))", icon: "plus") { start(in: .folder(path)) }
          .font(.ui(.subheadline)).padding(.trailing, -6)
      }
    }
    .font(.ui(.footnote, .medium))
    .foregroundStyle(group.kind == .waiting ? Theme.warning : Theme.secondary)
    .padding(.horizontal, 14)
    .frame(minHeight: 40)
    .padding(.top, 6)
    .accessibilityAddTraits(.isHeader)
  }

  private func title(_ group: ConversationGroup) -> String {
    switch group.kind {
    case .waiting: "Needs you"
    case .today: "Today"
    case .yesterday: "Yesterday"
    case .week: "Previous 7 days"
    case .older: "Older"
    case .folder(let path): PlainText.oneLine(PlainText.lastPart(path))
    case .noFolder: "No folder"
    }
  }

  private func more(_ count: Int, isAll: Bool, _ toggle: @escaping () -> Void) -> some View {
    Button(isAll ? "Show less" : "Show all \(count)", action: toggle)
      .font(.ui(.subheadline)).foregroundStyle(Theme.tertiary)
      .padding(.horizontal, 14).frame(minHeight: 44, alignment: .leading).contentShape(.rect)
      .buttonStyle(.row)
  }

  private func row(_ item: Conversation, withFolder: Bool = false) -> some View {
    let isShown = navigator.area == .mode(item.mode) && navigator.page(item.mode) == .conversation(item.id)
    return ConversationRow(
      conversation: item, activity: session.state?.active[item.id], isShown: isShown, withFolder: withFolder
    ) { navigator.go(to: .conversation(item.id), in: item.mode) }
    .contextMenu {
      Button("Rename", systemImage: "pencil") { edit.rename(item) }
      Button("Delete", systemImage: "trash", role: .destructive) { edit.deleting = item }
    } preview: {
      RowPreview(title: ConversationRow.title(item))
    }
  }

  // MARK: Search

  @ViewBuilder private var results: some View {
    let words = query.trimmingCharacters(in: .whitespaces)
    let found = matches(words), kept = portato.pages.pages.filter { $0.title.localizedStandardContains(words) }
    if kept.isEmpty {
      let count = "\(found.count) \(found.count == 1 ? "result" : "results")"
      heading(words.isEmpty ? "Recent" : found.isEmpty ? "No match" : count)
    } else {
      heading("Pages")
      ForEach(kept) { row($0) }
      if !found.isEmpty { heading("Conversations").padding(.top, 6) }
    }
    ForEach(found) { row($0, withFolder: true) }
  }

  /// Over both modes, as on the desktop.
  private func matches(_ words: String) -> [Conversation] {
    let all = ChatMode.listed.flatMap { session.conversations($0) ?? [] }.sorted { $0.updatedAt > $1.updatedAt }
    guard !words.isEmpty else { return Array(all.prefix(20)) }
    return all.filter {
      $0.title.localizedStandardContains(words)
        || ($0.mode == .work && ($0.folderName ?? "No folder").localizedStandardContains(words))
    }
  }

  // MARK: Bar

  private func start(in place: WorkPlace) {
    navigator.choose(place)
    navigator.go(to: .new, in: .work)
  }

  private var bar: some View {
    GlassEffectContainer {
      if isSearching {
        HStack(spacing: 10) {
          Image(systemName: "magnifyingglass").foregroundStyle(Theme.secondary).accessibilityHidden(true)
          TextField("", text: $query, prompt: Text("Search").foregroundStyle(Theme.tertiary))
            .focused($isTyping).submitLabel(.search).autocorrectionDisabled()
            .accessibilityLabel("Search conversations and pages")
            .onAppear { isTyping = true }
          IconButton("End search", icon: "xmark", area: CGSize(width: 44, height: 48), action: endSearch)
        }
        .padding(.leading, 16)
        .padding(.trailing, 2)
        .frame(minHeight: 48)
        .glassEffect(.regular.interactive(), in: .capsule)
        .glassEffectID("search", in: space)
      } else {
        HStack {
          Button {
            navigator.go(to: .new, in: mode)
          } label: {
            HStack(spacing: 9) {
              Image(systemName: "square.and.pencil")
              Text(mode == .chat ? "New chat" : "New work").contentTransition(.numericText())
                .lineLimit(1).minimumScaleFactor(0.7)
            }
            .font(.ui(.body, .medium))
            .foregroundStyle(Theme.background)
            .padding(.horizontal, 18)
            .frame(minHeight: 48)
            .background(Theme.foreground, in: .capsule)
          }
          .buttonStyle(.row)
          .transition(.swap)
          Spacer()
          HStack(spacing: 0) {
            IconButton("Search", icon: "magnifyingglass", area: CGSize(width: 48, height: 48)) {
              isSearching = true
            }
            IconButton("Settings", icon: "gearshape", area: CGSize(width: 48, height: 48)) {
              navigator.isSettingsOpen = true
            }
          }
          .font(.ui(.title3))
          .padding(.horizontal, 3)
          .glassEffect(.regular.interactive(), in: .capsule)
          .glassEffectID("search", in: space)
        }
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
      }
    }
    .padding(.horizontal, 24)
    .padding(.vertical, 8)
  }
}

/// The row itself is transparent. A long title has room here.
private struct RowPreview: View {
  let title: String

  var body: some View {
    Text(title).font(.ui(.body)).lineLimit(4)
      .padding(16).frame(width: 300, alignment: .leading).background(Theme.surface)
  }
}

private struct KeptPageRow: View {
  let page: KeptPage
  let open: () -> Void
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    let title = PlainText.viewTitle(page.title)
    Button(action: open) {
      Text(title).font(.ui(.body)).lineLimit(size.isAccessibilitySize ? 2 : 1).multilineTextAlignment(.leading)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .frame(minHeight: 44)
        .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel("\(title), kept \(page.keptAt.formatted(.relative(presentation: .named)))")
  }
}

/// One conversation: its title, and a mark while it waits or runs.
private struct ConversationRow: View {
  let conversation: Conversation
  let activity: HostState.Active?
  let isShown: Bool
  let withFolder: Bool
  let open: () -> Void
  @Environment(\.dynamicTypeSize) private var size

  static func title(_ conversation: Conversation) -> String {
    let title = PlainText.oneLine(conversation.title)
    return title.isEmpty ? "New conversation" : title
  }

  private var title: String { Self.title(conversation) }
  private var folder: String { conversation.folderName.map(PlainText.oneLine) ?? "No folder" }

  var body: some View {
    Button(action: open) {
      HStack(alignment: .firstTextBaseline, spacing: 9) {
        if activity?.waiting == true {
          StatusDot(color: Theme.warning)
        } else if activity?.busy == true {
          Spinner()
        }
        let isLarge = size.isAccessibilitySize
        let layout = isLarge
          ? AnyLayout(VStackLayout(alignment: .leading, spacing: 2))
          : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: 9))
        layout {
          Text(title).font(.ui(.body)).lineLimit(isLarge ? 2 : 1).multilineTextAlignment(.leading)
            .frame(maxWidth: .infinity, alignment: .leading)
          if withFolder, conversation.mode == .work {
            Text(folder).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).lineLimit(1)
          }
        }
      }
      .padding(.horizontal, 14)
      .padding(.vertical, 8)
      .frame(minHeight: 44)
      .background(isShown ? Theme.picked : .clear, in: .rect(cornerRadius: Theme.controlRadius, style: .continuous))
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(spoken)
    .accessibilityAddTraits(isShown ? [.isButton, .isSelected] : .isButton)
  }

  private var spoken: String {
    var parts = [title]
    if activity?.waiting == true {
      parts.append("Needs you")
    } else if activity?.busy == true {
      parts.append("Running")
    }
    if conversation.mode == .work { parts.append(conversation.folderName == nil ? folder : "Folder \(folder)") }
    parts.append(conversation.updatedAt.formatted(.relative(presentation: .named)))
    return parts.joined(separator: ", ")
  }
}

/// The rows fade at the ends of the list.
private struct EndFade: View {
  var body: some View {
    VStack(spacing: 0) {
      LinearGradient(colors: [.clear, .black], startPoint: .top, endPoint: .bottom).frame(height: 14)
      Color.black
      LinearGradient(colors: [.black, .clear], startPoint: .top, endPoint: .bottom).frame(height: 28)
    }
  }
}
