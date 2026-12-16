import PortatoKit
import SwiftUI

/// The git branch of the picked work folder. It opens the list of branches.
struct BranchRow: View {
  let session: HostSession
  let folder: String
  let repo: WorkGit.Repo
  let changed: (WorkGit) -> Void
  @State private var isOpen = false

  var body: some View {
    Button {
      isOpen = true
    } label: {
      HStack(spacing: 12) {
        Image(systemName: "arrow.triangle.branch").iconColumn(22).foregroundStyle(Theme.secondary)
        VStack(alignment: .leading, spacing: 2) {
          Text("Branch").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          Text(repo.isDetached ? "Detached at \(repo.head)" : PlainText.oneLine(repo.head))
            .font(.code(.subheadline)).lineLimit(1).truncationMode(.middle)
        }
        Spacer(minLength: 8)
        Image(systemName: "chevron.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
      }
      .padding(.horizontal, 12)
      .padding(.vertical, 10)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityElement(children: .combine)
    .accessibilityHint("Changes the branch")
    .sheet(isPresented: $isOpen) {
      BranchSheet(session: session, folder: folder, repo: repo, changed: changed)
    }
  }
}

private struct BranchSheet: View {
  let session: HostSession
  let folder: String
  let repo: WorkGit.Repo
  let changed: (WorkGit) -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var query = ""
  @State private var waiting: String?
  @State private var problem: String?
  /// Git's own words.
  @State private var refusal: String?

  private var name: String { PlainText.oneLine(PlainText.lastPart(folder)) }
  private var shown: [WorkGit.Branch] {
    let word = query.trimmingCharacters(in: .whitespaces)
    return repo.branches.filter { word.isEmpty || $0.name.localizedStandardContains(word) }
  }

  /// Why no branch can be picked now.
  private var blocked: String? {
    if repo.busy > 0 { return "A Work conversation is running here." }
    guard let changes = repo.changes else {
      return "Could not check \(name) for uncommitted changes, so the branch cannot change now."
    }
    if changes == 1 { return "\(name) has 1 uncommitted change. Commit or stash it to change the branch." }
    return changes > 1
      ? "\(name) has \(changes) uncommitted changes. Commit or stash them to change the branch." : nil
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 12) {
          if let blocked { ProblemLine(text: blocked, tone: .warning) }
          if let problem { ProblemLine(text: problem) }
          if let refusal { ExactWell(title: "Git did not switch", text: PlainText.visible(refusal)) }
          if shown.isEmpty {
            Text(query.isEmpty ? "No other branches." : "No branch matches “\(query)”.")
              .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
          } else {
            VStack(spacing: 0) {
              ForEach(shown) { branch in
                if branch.id != shown.first?.id { Divider().overlay(Theme.border) }
                row(branch)
              }
            }
            .card()
          }
          if repo.total > repo.branches.count {
            Text("Showing the \(repo.branches.count) newest of \(repo.total) branches.")
              .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          }
        }
        .padding(20)
      }
      .background(Theme.surface)
      .navigationTitle("Branches")
      .navigationBarTitleDisplayMode(.inline)
      .searchable(text: $query, prompt: "Search branches")
      .textInputAutocapitalization(.never)
      .autocorrectionDisabled()
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
    // A conversation that ran here can have ended since the page opened.
    .task { if let now = try? await session.git(in: folder) { changed(now) } }
  }

  private func row(_ branch: WorkGit.Branch) -> some View {
    Button {
      Task { await pick(branch.name) }
    } label: {
      HStack(spacing: 12) {
        VStack(alignment: .leading, spacing: 2) {
          Text(PlainText.oneLine(branch.name)).font(.code(.footnote)).lineLimit(1).truncationMode(.middle)
          if let elsewhere = branch.elsewhere {
            Text("Checked out in \(PlainText.oneLine(PlainText.lastPart(elsewhere)))")
              .font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          }
        }
        Spacer(minLength: 0)
        if waiting == branch.name {
          ProgressView().controlSize(.small)
        } else if branch.isCurrent {
          Image(systemName: "checkmark").font(.ui(.body, .medium))
        }
      }
      .foregroundStyle(branch.elsewhere != nil || (blocked != nil && !branch.isCurrent) ? Theme.tertiary : Theme.foreground)
      .padding(.horizontal, 14)
      .frame(minHeight: 48)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .disabled(branch.isCurrent || branch.elsewhere != nil || blocked != nil || waiting != nil)
    .accessibilityAddTraits(branch.isCurrent ? .isSelected : [])
  }

  private func pick(_ branch: String) async {
    waiting = branch
    (problem, refusal) = (nil, nil)
    defer { waiting = nil }
    do throws(RemoteError) {
      let end = try await session.switchBranch(branch, in: folder)
      changed(end.git)
      if end.timedOut {
        problem = "Git did not finish in 2 minutes and was stopped. Check the folder in a terminal."
      } else if let words = end.refusal {
        refusal = words
      } else {
        dismiss()
      }
    } catch {
      problem = error.message
    }
  }
}
