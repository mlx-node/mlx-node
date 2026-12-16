import PortatoKit
import SwiftUI

/// Walks the host's folders.
struct FolderBrowser: View {
  let session: HostSession
  let start: String?
  /// The folder goes with a message; it is not the work folder.
  var isAttaching = false
  let choose: (String) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var listing: FolderListing?
  @State private var problem: String?
  @State private var loading: String?

  var body: some View {
    NavigationStack {
      VStack(spacing: 0) {
        if let listing { breadcrumb(listing) }
        list
      }
      .background(Theme.background)
      .navigationTitle("Folders on \(session.host.name)")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
      .safeAreaInset(edge: .bottom) {
        VStack(spacing: 8) {
          if let problem { ProblemLine(text: problem) }
          Button(isAttaching ? "Attach this folder" : "Choose this folder") {
            if let listing { choose(listing.path) }
            dismiss()
          }
          .buttonStyle(.portato())
          .disabled(listing == nil || loading != nil || listing?.path == listing?.home)
          if listing?.path == listing?.home, listing != nil {
            Text("Your home folder cannot be \(isAttaching ? "attached" : "a work folder"). Choose a folder inside it.")
              .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(Theme.background)
      }
    }
    .foregroundStyle(Theme.foreground)
    .task {
      await open(start)
      if listing == nil, start != nil { await open(nil) }
    }
  }

  @ViewBuilder private var list: some View {
    if let listing {
      List {
        if let parent = listing.parent {
          row("Parent folder", icon: "arrow.up", path: parent, isGit: false)
        }
        ForEach(listing.entries) { row(PlainText.oneLine($0.name), icon: "folder", path: $0.path, isGit: $0.isGitRepo) }
        if listing.entries.isEmpty {
          Text("No folders here").font(.ui(.subheadline)).foregroundStyle(Theme.tertiary)
            .listRowBackground(Theme.background)
        }
      }
      .listStyle(.plain)
      .scrollContentBackground(.hidden)
      .id(listing.path)
      .transition(.opacity)
    } else {
      Spacer()
      if problem == nil { ProgressView() }
      Spacer()
    }
  }

  private func row(_ name: String, icon: String, path: String, isGit: Bool) -> some View {
    Button {
      Task { await open(path) }
    } label: {
      HStack(spacing: 12) {
        Image(systemName: icon).iconColumn(24).foregroundStyle(Theme.secondary)
        Text(name).lineLimit(1)
        if isGit {
          Image(systemName: "arrow.triangle.branch").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
            .accessibilityLabel("Git repository")
        }
        Spacer(minLength: 0)
        if loading == path {
          ProgressView().controlSize(.small)
        } else {
          Image(systemName: "chevron.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
        }
      }
      .frame(minHeight: 32)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .disabled(loading != nil)
    .listRowBackground(Theme.background)
    .listRowSeparatorTint(Theme.border)
  }

  private func breadcrumb(_ listing: FolderListing) -> some View {
    let parts = crumbs(listing)
    return ScrollView(.horizontal) {
      HStack(spacing: 2) {
        ForEach(Array(parts.enumerated()), id: \.offset) { index, part in
          if index > 0 {
            Image(systemName: "chevron.right").font(.ui(.caption2)).foregroundStyle(Theme.tertiary)
              .accessibilityHidden(true)
          }
          Button(part.name) { Task { await open(part.path) } }
            .font(.ui(.footnote, index == parts.count - 1 ? .medium : .regular))
            .foregroundStyle(index == parts.count - 1 ? Theme.foreground : Theme.secondary)
            .buttonStyle(.plain)
            .padding(.horizontal, 4)
            .frame(minHeight: 44)
            .disabled(loading != nil || index == parts.count - 1)
        }
      }
      .padding(.horizontal, 16)
    }
    .scrollIndicators(.hidden)
    .defaultScrollAnchor(.trailing, for: .initialOffset)
    .overlay(alignment: .bottom) { Theme.border.frame(height: 1) }
  }

  /// The path from the home folder, or from the top of the disk.
  private func crumbs(_ listing: FolderListing) -> [(name: String, path: String)] {
    let isInHome = listing.path == listing.home || listing.path.hasPrefix(listing.home + "/")
    var path = isInHome ? listing.home : ""
    var crumbs = [(name: isInHome ? "Home" : "/", path: isInHome ? listing.home : "/")]
    for part in listing.path.dropFirst(path.count).split(separator: "/") {
      path += "/" + part
      crumbs.append((PlainText.oneLine(String(part)), path))
    }
    return crumbs
  }

  private func open(_ path: String?) async {
    guard loading == nil else { return }
    loading = path ?? ""
    defer { loading = nil }
    do throws(RemoteError) {
      listing = try await session.folders(in: path)
      problem = nil
    } catch {
      problem = error.message
    }
  }
}
