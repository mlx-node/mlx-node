import Foundation

/// Git in a Work folder.
public enum WorkGit: Sendable, Equatable {
  public struct Branch: Sendable, Equatable, Identifiable {
    public var name: String
    public var isCurrent: Bool
    /// Another worktree that has it checked out.
    public var elsewhere: String?
    public var id: String { name }
  }
  public struct Repo: Sendable, Equatable {
    /// The branch, or the short hash of a detached commit.
    public var head: String
    public var isDetached: Bool
    public var branches: [Branch]
    public var total: Int
    /// Work conversations that work in the folder now.
    public var busy: Int
    /// Nil when git could not count them.
    public var changes: Int?
  }
  case none
  case repo(Repo)

  init(_ json: JSON) {
    guard json.kind.string == "repo" else {
      self = .none
      return
    }
    let detached = json.head.detached.string
    self = .repo(
      Repo(
        head: json.head.branch.string ?? json.head.unborn.string ?? detached ?? "", isDetached: detached != nil,
        branches: json.branches.array.compactMap { branch in
          branch.name.string.map {
            Branch(name: $0, isCurrent: branch.current.bool ?? false, elsewhere: branch.elsewhere.string)
          }
        }, total: json.total.int ?? 0, busy: json.busy.int ?? 0, changes: json.changes.int))
  }
}

/// A switch of the branch: nil when it worked, else git's own words.
public struct WorkSwitch: Sendable, Equatable {
  public var refusal: String?
  public var timedOut: Bool
  public var git: WorkGit

  init(_ json: JSON) {
    refusal = json.outcome.string == "refused" ? json.text.string ?? "" : nil
    timedOut = json.outcome.string == "timeout"
    git = WorkGit(json.git)
  }
}

/// The host's answer for a folder that a message wants to attach.
public enum FolderCheck: Sendable, Equatable {
  case ok(path: String, name: String)
  /// `bad-path`, `not-absolute`, `missing`, `not-directory`, `unreadable`, `root`, `home`, `app-data`.
  case refused(String)

  init(_ json: JSON) {
    if json.ok.bool == true, let path = json.path.string {
      self = .ok(path: path, name: json.name.string ?? path)
    } else {
      self = .refused(json.problem.string ?? "bad-path")
    }
  }
}
