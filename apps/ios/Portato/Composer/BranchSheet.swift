import PortatoKit
import SwiftUI

/// The branches of a work folder. A tap switches the folder to one.
struct BranchSheet: View {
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
        LazyVStack(alignment: .leading, spacing: 0) {
          VStack(alignment: .leading, spacing: 12) {
            if let blocked { ProblemLine(text: blocked, tone: .warning) }
            if let problem { ProblemLine(text: problem) }
            if let refusal { ExactWell(title: "Git did not switch", text: PlainText.visible(refusal)) }
            if shown.isEmpty {
              Text(query.isEmpty ? "No other branches." : "No branch matches “\(query)”.")
                .font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
            }
          }
          .padding(.horizontal, 20)
          ForEach(shown) { branch in
            PickRow(
              PlainText.oneLine(branch.name),
              branch.elsewhere.map { "Checked out in \(PlainText.oneLine(PlainText.lastPart($0)))" },
              icon: "arrow.triangle.branch", isCode: true, isPicked: branch.isCurrent, isWaiting: waiting == branch.name
            ) {
              if branch.isCurrent { dismiss() } else { Task { await pick(branch.name) } }
            }
            .disabled(waiting != nil || (!branch.isCurrent && (branch.elsewhere != nil || blocked != nil)))
          }
          if repo.total > repo.branches.count {
            Text("The \(repo.branches.count) newest of \(repo.total) branches")
              .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
              .padding(.horizontal, 20).padding(.top, 10)
          }
        }
        .padding(.bottom, 12)
      }
      .navigationTitle("Branch")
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
