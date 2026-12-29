import SwiftUI

/// The rows of a menu, with the search field over them when there are many.
struct MenuList: View {
  static let radius: CGFloat = 16
  private static let edge: CGFloat = 5
  /// The most width, when its trigger is not wider.
  private static let most: CGFloat = 340
  /// The least width when longer names can come later.
  private static let roomy: CGFloat = 280

  @Bindable var model: MenuModel
  /// The least width.
  var least: CGFloat = 180
  /// The room that the screen has for it. Then the rows scroll.
  var room = MenuRoom()
  let pick: (MenuRow) -> Void
  @State private var glide = Glide()
  /// Nil before the first layout, which says how high the rows want to be.
  @State private var rows: CGFloat?
  @State private var field: CGFloat = 0
  @State private var ends = Ends()
  /// Where the pointer was when a key moved the highlight. A row that scrolls under it does not take that.
  @State private var resting: CGPoint?
  @FocusState private var isSearching: Bool

  private struct Ends: Equatable {
    var top = false
    var bottom = false
  }

  var body: some View {
    let least = model.keepsRoom ? max(least, Self.roomy) : least
    FitWidth(least: least, most: max(least, Self.most)) {
      VStack(spacing: 0) {
        if let prompt = model.prompt {
          MenuSearch(prompt: prompt, text: $model.query)
            .focused($isSearching)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: {
              field = $0
              model.top = $0
            }
          Hairline()
        }
        ScrollViewReader { scroll in
          ScrollView {
            list
              .padding(.horizontal, Self.edge)
              .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { rows = $0 + 2 * Self.edge }
          }
          // Not a padding: the first and the last row keep it when a key brings them on the screen.
          .contentMargins(.vertical, Self.edge, for: .scrollContent)
          .scrollBounceBehavior(.basedOnSize)
          .onScrollGeometryChange(for: Ends.self) { place in
            Ends(top: place.visibleRect.minY > 1, bottom: place.visibleRect.maxY < place.contentSize.height - 1)
          } action: { _, new in
            ends = new
          }
          .mask { fades }
          .onChange(of: model.highlighted) { follow(scroll) }
          // Rows that came later can stand above the highlighted one.
          .onChange(of: model.looking) { follow(scroll) }
          .onAppear {
            follow(scroll)
            if let start = model.start { scroll.scrollTo(start, anchor: .center) }
          }
        }
        .frame(height: height)
      }
    }
    .onAppear { isSearching = model.prompt != nil }
  }

  private var height: CGFloat? {
    let most = max(0, room.most - (model.prompt == nil ? 0 : field + 1))
    return rows.map { model.keepsRoom && most.isFinite ? most : min($0, most) }
  }

  private var list: some View {
    GlideArea(radius: MenuList.radius - Self.edge, glide: glide) {
      VStack(alignment: .leading, spacing: 0) {
        let groups = model.shown
        ForEach(groups.indices, id: \.self) { index in
          if index > 0 { Hairline().padding(.horizontal, 4).padding(.vertical, 5) }
          if let title = groups[index].title {
            Text(title).font(.ui(.caption, .medium)).foregroundStyle(Theme.tertiary)
              .padding(.horizontal, 9).padding(.top, 5).padding(.bottom, 3)
          }
          ForEach(groups[index].rows) { row in
            MenuRowView(row: row, pick: { pick(row) }) { isOver in
              if isOver, row.isOn, resting != NSEvent.mouseLocation { model.point(at: row.id) }
            }
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { model.frames[row.id] = $0 }
            .glides(row.id)
            .id(row.id)
          }
        }
        if let looking = model.looking {
          if !groups.allSatisfy(\.rows.isEmpty) { Hairline().padding(.horizontal, 4).padding(.vertical, 5) }
          line(looking)
        } else if groups.allSatisfy(\.rows.isEmpty) {
          line("Nothing with this name")
        }
      }
      .frame(maxWidth: .infinity, alignment: .leading)
    }
    .onHover { if !$0, !model.isByKey { model.point(at: nil) } }
  }

  private func line(_ words: String) -> some View {
    Text(words).font(.ui(.callout)).foregroundStyle(Theme.secondary).padding(.horizontal, 9).frame(minHeight: 30)
  }

  /// The end of a list that goes on is soft.
  private var fades: some View {
    VStack(spacing: 0) {
      LinearGradient(colors: [.black.opacity(ends.top ? 0 : 1), .black], startPoint: .top, endPoint: .bottom)
        .frame(height: 18)
      Color.black
      LinearGradient(colors: [.black, .black.opacity(ends.bottom ? 0 : 1)], startPoint: .top, endPoint: .bottom)
        .frame(height: 18)
    }
    .animation(Motion.instant, value: ends)
  }

  /// The highlight goes where the model says, and the keys bring the row on the screen.
  private func follow(_ scroll: ScrollViewProxy) {
    resting = model.isByKey ? NSEvent.mouseLocation : nil
    guard let id = model.highlighted else { return glide.leave() }
    glide.go(to: id, moves: !model.isByKey)
    // Not the row itself: at the end of the list the next one would stand on the soft edge.
    if let next = model.beyond { scroll.scrollTo(next) }
  }
}

/// The height that a menu can have. Its window knows that only when it knows how high the menu wants to be.
@Observable
final class MenuRoom {
  var most: CGFloat

  init(most: CGFloat = .infinity) { self.most = most }
}

private struct MenuRowView: View {
  let row: MenuRow
  let pick: () -> Void
  let over: (Bool) -> Void
  @State private var isSeen = false

  var body: some View {
    HStack(alignment: row.note == nil ? .center : .firstTextBaseline, spacing: 10) {
      if let icon = row.icon { LegatoIcon(icon).foregroundStyle(row.tone.color) }
      if let app = row.app {
        // The icon of an app is a file, and a menu can have some hundred apps.
        AppIcon(id: isSeen ? app : nil, side: 20).onScrollVisibilityChange(threshold: 0.01) { if $0 { isSeen = true } }
      }
      VStack(alignment: .leading, spacing: 1) {
        Text(row.title)
        if let note = row.note { Text(note).font(.ui(.caption)).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.leading)
      Spacer(minLength: 14)
      HStack(spacing: 10) {
        if row.isPicked { LegatoIcon("checkmark", size: 14) }
        if let keys = row.keys { QuietKeys(keys).foregroundStyle(Theme.tertiary) }
      }
    }
    .font(.ui(.callout))
    .opacity(row.isOn ? 1 : 0.4)
    .padding(.horizontal, 9)
    .padding(.vertical, row.note == nil ? 0 : 6)
    .frame(minHeight: 30)
    .contentShape(.rect)
    .onHover(perform: over)
    // Not a button: the keys stay with the search field or with the window of the trigger.
    .onTapGesture { if row.isOn { pick() } }
  }
}

private struct MenuSearch: View {
  let prompt: String
  @Binding var text: String

  var body: some View {
    HStack(spacing: 10) {
      LegatoIcon("magnifyingglass", size: 14).foregroundStyle(Theme.tertiary)
      TextField(prompt, text: $text, prompt: Text(prompt).foregroundStyle(Theme.tertiary))
        .textFieldStyle(.plain)
        .font(.ui(.callout))
    }
    .padding(.horizontal, 14)
    .frame(height: 38)
  }
}

/// As wide as its content wants to be, between two ends. A window has its width for good, also while a search leaves
/// only short rows.
private struct FitWidth: Layout {
  let least: CGFloat
  let most: CGFloat

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let own = subviews.map { $0.sizeThatFits(.unspecified).width.rounded(.up) }.max() ?? 0
    let width = proposal.width.flatMap { $0.isFinite && $0 > 0 ? $0 : nil } ?? max(least, min(most, own))
    let height = subviews.map { $0.sizeThatFits(ProposedViewSize(width: width, height: proposal.height)).height }.max()
    return CGSize(width: width, height: height ?? 0)
  }

  nonisolated func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews { view.place(at: bounds.origin, proposal: ProposedViewSize(bounds.size)) }
  }
}
