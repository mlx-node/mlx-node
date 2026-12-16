import PortatoKit
import SwiftUI

/// The strip under the box of a new Work conversation: its folder, and the git branch of the folder.
struct PlaceTray: View {
  let session: HostSession
  let place: WorkPlace
  let git: WorkGit?
  let recent: [String]
  let changed: (WorkGit, _ folder: String) -> Void
  let choose: (WorkPlace) -> Void
  @State private var isFolderOpen = false
  @State private var isBranchOpen = false
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    let layout = size.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8)) : AnyLayout(HStackLayout(spacing: 8))
    layout {
      chip(name, icon: place == .noFolder ? "folder.badge.plus" : "folder", isDashed: place.path == nil) {
        isFolderOpen = true
      }
      .layoutPriority(1)
      .accessibilityLabel("Folder: \(name)")
      .accessibilityHint("Changes the folder")
      if place.path != nil, case .repo(let repo) = git {
        chip(PlainText.oneLine(repo.head), icon: "arrow.triangle.branch", isCode: true) { isBranchOpen = true }
          .accessibilityLabel(repo.isDetached ? "Detached at \(repo.head)" : "Branch: \(repo.head)")
          .accessibilityHint("Changes the branch")
          .transition(.opacity)
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 10)
    .padding(.vertical, 4)
    .motion(Motion.smooth, value: git)
    .motion(Motion.smooth, value: place)
    .sheet(isPresented: $isFolderOpen) {
      FolderSheet(
        session: session, place: place, recent: recent, scratchRoot: session.state?.scratchRoot ?? "~/Portato"
      ) {
        choose($0)
        isFolderOpen = false
      }
    }
    .sheet(isPresented: $isBranchOpen) {
      if let path = place.path, case .repo(let repo) = git {
        BranchSheet(session: session, folder: path, repo: repo) { changed($0, path) }
      }
    }
    #if DEBUG
      .onAppear { isFolderOpen = ["folder", "folder-browser"].contains(Demo.screen) }
    #endif
  }

  private var name: String {
    switch place {
    case .none: "Choose a folder"
    case .folder(let path): PlainText.oneLine(PlainText.lastPart(path))
    case .noFolder: "No folder"
    }
  }

  private func chip(
    _ text: String, icon: String, isCode: Bool = false, isDashed: Bool = false, action: @escaping () -> Void
  ) -> some View {
    Button(action: action) {
      HStack(spacing: 6) {
        Image(systemName: icon).font(.ui(.caption)).foregroundStyle(Theme.secondary)
        Text(text).font(isCode ? .code(.footnote) : .ui(.footnote, .medium)).lineLimit(1).truncationMode(.middle)
          .contentTransition(.opacity)
      }
      .foregroundStyle(isDashed ? Theme.secondary : Theme.foreground)
      .padding(.horizontal, 11)
      .frame(minHeight: 32)
      .background(isDashed ? .clear : Theme.surface, in: .capsule)
      .overlay {
        Capsule().strokeBorder(
          isDashed ? Theme.borderStrong : Theme.border, style: StrokeStyle(lineWidth: 1, dash: isDashed ? [4, 3] : []))
      }
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
  }
}

/// The recent folders, no folder, or any other one. One tap picks and closes.
private struct FolderSheet: View {
  let session: HostSession
  let place: WorkPlace
  let recent: [String]
  let scratchRoot: String
  let choose: (WorkPlace) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var isBrowsing = false

  /// The picked folder has a row too when it is not a recent one.
  private var folders: [String] {
    guard let path = place.path, !recent.contains(path) else { return recent }
    return [path] + recent
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(spacing: 0) {
          ForEach(folders, id: \.self) { path in
            PickRow(
              PlainText.oneLine(PlainText.lastPart(path)), short(path), icon: "folder", isPicked: place.path == path
            ) { choose(.folder(path)) }
          }
          PickRow(
            "No folder", "A new empty folder in \(short(scratchRoot))", icon: "folder.badge.plus",
            isPicked: place == .noFolder
          ) { choose(.noFolder) }
          Divider().overlay(Theme.border).padding(.horizontal, 20).padding(.vertical, 6)
          PickRow("Choose another folder…", icon: "magnifyingglass") { isBrowsing = true }
            .disabled(!session.link.isOnline)
        }
        .padding(.bottom, 12)
      }
      .navigationTitle("Folder")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sheet(isPresented: $isBrowsing) {
      FolderBrowser(session: session, start: place.path) { choose(.folder($0)) }
    }
    #if DEBUG
      .onAppear { isBrowsing = Demo.screen == "folder-browser" }
    #endif
  }

  /// The host makes the "No folder" folders in `Portato` in the home folder, so that gives the home folder.
  private func short(_ path: String) -> String {
    let path = PlainText.oneLine(path)
    let end = "/Portato"
    guard scratchRoot.hasSuffix(end), scratchRoot.count > end.count else { return path }
    let home = scratchRoot.dropLast(end.count)
    return path.hasPrefix(home + "/") ? "~" + path.dropFirst(home.count) : path
  }
}

/// One choice in the folder sheet and in the branch sheet.
struct PickRow: View {
  let title: String
  let detail: String?
  let icon: String
  let isCode: Bool
  let isPicked: Bool
  let isWaiting: Bool
  let action: () -> Void
  @Environment(\.dynamicTypeSize) private var size
  @Environment(\.isEnabled) private var isEnabled

  init(
    _ title: String, _ detail: String? = nil, icon: String, isCode: Bool = false, isPicked: Bool = false,
    isWaiting: Bool = false, action: @escaping () -> Void
  ) {
    (self.title, self.detail, self.icon, self.isCode) = (title, detail, icon, isCode)
    (self.isPicked, self.isWaiting, self.action) = (isPicked, isWaiting, action)
  }

  var body: some View {
    Button(action: action) {
      HStack(spacing: 14) {
        Image(systemName: icon).iconColumn(24).foregroundStyle(Theme.secondary)
        VStack(alignment: .leading, spacing: 2) {
          Text(title).font(isCode ? .code(.subheadline) : .ui(.body)).truncationMode(.middle)
          if let detail {
            Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.tertiary).truncationMode(.head)
          }
        }
        .lineLimit(size.isAccessibilitySize ? 2 : 1)
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
        if isWaiting {
          ProgressView().controlSize(.small)
        } else if isPicked {
          Image(systemName: "checkmark").font(.ui(.body, .medium))
        }
      }
      .foregroundStyle(isEnabled || isPicked || isWaiting ? Theme.foreground : Theme.tertiary)
      .padding(.horizontal, 20)
      .padding(.vertical, 8)
      .frame(minHeight: 56)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }
}
