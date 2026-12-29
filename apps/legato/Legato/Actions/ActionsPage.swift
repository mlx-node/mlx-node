import LegatoKit
import SwiftUI

/// The actions of the person, in the order that every menu of the app and the keyboard has.
struct ActionsPage: View {
  @Environment(AppModel.self) private var app
  @State private var path: [WritingAction.ID] = []
  @State private var isAdding = false
  /// The action that was dragged last, new with each drag.
  @State private var moved = Moved()

  private struct Moved: Hashable {
    var count = 0
    var id: WritingAction.ID?
  }

  var body: some View {
    NavigationStack(path: $path) {
      ScrollViewReader { scroll in
        list
          // The list of iOS 27 can draw a drag twice and then shows another order than the saved one. A new list after
          // each drag cannot.
          .id(moved)
          .onChange(of: moved) { if let id = moved.id { scroll.scrollTo(id) } }
      }
      .background(Theme.background)
      .navigationTitle("Actions")
      .toolbar {
        ToolbarItem(placement: .primaryAction) {
          Button("New action", systemImage: "plus") { isAdding = true }
        }
      }
      .navigationDestination(for: WritingAction.ID.self) { id in
        ActionPage(id: id) { path = [$0] }.id(id)
      }
    }
    .foregroundStyle(Theme.foreground)
    .onChange(of: path) { if path.isEmpty { app.settings.actions.removeAll(where: \.isBlank) } }
    .sheet(isPresented: $isAdding) {
      NewActionSheet { action in
        app.settings.actions.append(action)
        isAdding = false
        path = [action.id]
      }
    }
    #if DEBUG
      .onAppear {
        if let id = Demo.openAction { path = [id] }
        if Demo.isOn, Demo.screen == "action-new" { isAdding = true }
      }
    #endif
  }

  private var list: some View {
    @Bindable var store = app.store
    return List {
      Text("Hold an action and drag it to its place. The first ones stand first in the keyboard too.")
        .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        .plainRow()
        .moveDisabled(true)
      ForEach(store.settings.actions) { action in
        ActionRow(action: action, isOn: $store.settings.actions[id: action.id].isOn) { path.append(action.id) }
          .listRowBackground(Color.clear)
          .listRowInsets(EdgeInsets(top: 4, leading: 20, bottom: 4, trailing: 20))
          .listRowSeparatorTint(Theme.border)
          .swipeActions(edge: .trailing, allowsFullSwipe: false) {
            if action.builtin == nil {
              Button("Delete", systemImage: "trash", role: .destructive) {
                store.settings.actions.removeAll { $0.id == action.id }
              }
              .tint(Theme.danger)
            }
          }
      }
      .onMove { from, to in
        let actions = store.settings.actions
        // The list can get shorter during a drag, see `subscript(id:)`.
        guard to <= actions.count, from.allSatisfy(actions.indices.contains) else { return }
        let id = from.first.map { actions[$0].id }
        store.settings.actions.move(fromOffsets: from, toOffset: to)
        moved = Moved(count: moved.count + 1, id: id)
      }
    }
    .listStyle(.plain)
    .readableList()
  }
}

extension WritingAction {
  /// A new action that the person left without a word in it.
  fileprivate var isBlank: Bool {
    builtin == nil && name.allSatisfy(\.isWhitespace) && instruction.allSatisfy(\.isWhitespace)
  }
}

private struct ActionRow: View {
  let action: WritingAction
  @Binding var isOn: Bool
  let open: () -> Void
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    HStack(spacing: 12) {
      Button(action: open) {
        HStack(spacing: 12) {
          // The largest letters need the whole width for one word.
          if !type.isAccessibilitySize { ActionIconTile(symbol: action.symbol) }
          VStack(alignment: .leading, spacing: 2) {
            Text(action.shownName).font(.ui(.body, .medium)).lines(2)
            if let keyword = action.keyword, !keyword.isEmpty {
              Text(keyword).font(.code(.footnote)).foregroundStyle(Theme.tertiary)
            }
          }
          Spacer(minLength: 0)
        }
        .opacity(isOn ? 1 : 0.5)
        .frame(minHeight: 56)
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      Toggle("Show \(action.shownName)", isOn: $isOn).labelsHidden().tint(Theme.success)
    }
    .motion(Motion.fast, value: isOn)
  }
}
