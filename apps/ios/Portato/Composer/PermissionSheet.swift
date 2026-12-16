import PortatoKit
import SwiftUI

extension PermissionMode {
  var tone: Tone { self == .ask ? .neutral : self == .auto ? .info : .danger }
  var icon: String { self == .ask ? "shield" : self == .auto ? "checkmark.shield" : "shield.slash" }

  /// What the list of modes says about this default.
  var startNote: String {
    self == .ask
      ? "A new conversation starts in Ask." : "A new conversation starts in \(name), your default in Settings."
  }
  var newNote: String {
    """
    For this new conversation only. It goes back to \(self == .ask ? name : "\(name), your default,") when you change \
    the folder or leave this screen.
    """
  }

  func note(folder: String, temp: String?) -> String {
    switch self {
    case .ask: return "Each command and edit asks first."
    case .auto:
      if let temp = temp.map(PlainText.unbroken) {
        return
          """
          Plain commands and edits in \(folder) run. In \(temp) too: commands read and change your files there with \
          no card. The rest asks.
          """
      }
      return "Plain commands and edits in \(folder) run. The rest asks."
    case .bypass:
      return
        """
        Commands, edits, tools and browser actions run without asking. A plan, or a request that offers Deny but not \
        \"Allow once\", still waits for you.
        """
    }
  }
}

/// The three permission modes of a Work conversation. A move up shows the desktop's whole safety text first.
struct PermissionSheet: View {
  let current: PermissionMode
  /// The name of the work folder.
  let folderName: String?
  let hostName: String
  let temp: String?
  let startMode: PermissionMode
  /// Nil until the host tells; no move up before.
  let hasHooks: Bool?
  /// The conversation does not exist yet.
  var isNew = false
  /// The open requests. A permission or plan card keeps Auto off until it has an answer.
  var open: [Interaction] = []
  /// The conversation whose folder has never-allow rules, and their number.
  var rules: (store: ThreadStore, count: Int)?
  /// Gives the sentence of a failure, or nil.
  let pick: (PermissionMode) async -> String?
  @Environment(\.dismiss) private var dismiss
  @State private var asking: PermissionMode?
  @State private var problem: String?
  @State private var changes = 0
  @State private var detent = PresentationDetent.medium

  private var folder: String {
    folderName.map(PlainText.oneLine) ?? "the work folder"
  }
  private var cards: Int {
    open.count { if case .permission = $0.body { true } else if case .plan = $0.body { true } else { false } }
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        Group {
          if let asking {
            ModeConfirm(
              mode: asking, folder: folder, temp: temp.map(PlainText.unbroken), hasHooks: hasHooks ?? false,
              startMode: startMode, isNew: isNew, cards: cards, hostName: hostName)
          } else {
            modes
          }
        }
        .transition(.opacity)
        .padding(20)
        if let problem { ProblemLine(text: problem).padding(.horizontal, 20) }
      }
      .safeAreaInset(edge: .bottom) { if let asking { confirm(asking) } }
      .background(Theme.surface)
      .navigationTitle(asking == nil ? "Permission mode" : "")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        if asking != nil {
          ToolbarItem(placement: .topBarLeading) {
            Button("Back", systemImage: "chevron.left") { asking = nil }
          }
        }
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .motion(Motion.smooth, value: asking)
    .presentationDetents([.medium, .large], selection: $detent)
    .onChange(of: asking) { _, asking in if asking != nil { detent = .large } }
    .presentationDragIndicator(.visible)
    .sensoryFeedback(.selection, trigger: changes)
    .sensoryFeedback(.error, trigger: problem) { _, problem in problem != nil }
  }

  private var modes: some View {
    VStack(alignment: .leading, spacing: 16) {
      VStack(spacing: 0) {
        ForEach(PermissionMode.allCases, id: \.self) { mode in
          if mode != .ask { Divider().overlay(Theme.border) }
          row(mode)
        }
      }
      .card()
      if let rules, rules.count > 0 {
        NavigationLink {
          NeverRulesList(store: rules.store, folder: folder)
        } label: {
          HStack(spacing: 12) {
            Image(systemName: "nosign").iconColumn(24).foregroundStyle(Theme.secondary)
            Text("Never allowed · \(rules.count)")
            Spacer(minLength: 0)
            Image(systemName: "chevron.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          }
          .padding(.horizontal, 14)
          .frame(minHeight: 48)
          .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .card()
      }
      Text(isNew ? startMode.newNote : startMode.startNote).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private func row(_ mode: PermissionMode) -> some View {
    let isWaiting = mode == .auto && current == .ask && cards > 0
    return AsyncButton {
      problem = nil
      if mode == current { return dismiss() }
      if mode > current { return asking = mode }
      await change(mode)
    } label: {
      HStack(alignment: .firstTextBaseline, spacing: 12) {
        Image(systemName: mode.icon).iconColumn(24).foregroundStyle(mode.tone.color)
        VStack(alignment: .leading, spacing: 3) {
          Text(mode.name).font(.ui(.body, .medium))
            .foregroundStyle(mode == .bypass ? Theme.danger : Theme.foreground)
          Text(isWaiting ? "Answer the open request first." : mode.note(folder: folder, temp: temp))
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.leading)
        }
        Spacer(minLength: 0)
        if mode == current { Image(systemName: "checkmark").font(.ui(.body, .medium)) }
      }
      .padding(14)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .disabled(isWaiting)
    .accessibilityAddTraits(mode == current ? .isSelected : [])
  }

  private func confirm(_ mode: PermissionMode) -> some View {
    HStack(spacing: 12) {
      Button("Cancel") { asking = nil }.buttonStyle(.portato(.secondary))
      AsyncButton("Switch to \(mode.name)") { await change(mode) }
        .buttonStyle(.portato(mode == .bypass ? .dangerFill : .primary))
        .disabled(hasHooks == nil)
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 12)
    .background(Theme.surface)
    .overlay(alignment: .top) { Theme.border.frame(height: 1) }
  }

  private func change(_ mode: PermissionMode) async {
    problem = await pick(mode)
    if problem == nil {
      changes += 1
      dismiss()
    }
  }
}

/// The desktop's whole safety text for a move up. Only the host's name is added.
private struct ModeConfirm: View {
  let mode: PermissionMode
  let folder: String
  let temp: String?
  let hasHooks: Bool
  let startMode: PermissionMode
  let isNew: Bool
  let cards: Int
  let hostName: String

  private var place: String { temp.map { "\(folder) or \($0)" } ?? folder }

  private var lines: [String] {
    var lines: [String] = []
    if mode == .auto {
      lines.append(
        """
        Edits in \(place) and plain commands on the app's list run without asking. A plain command uses only known \
        commands and options, and each write lands inside \(place).
        """
      )
      if let temp {
        lines.append(
          """
          In \(temp) too, commands read and change your own files with no card. Project tools, scripts, deletes, the \
          top of \(temp), and folders that look private or are not yours still ask.
          """
        )
      }
      lines.append(
        """
        All other commands still ask. For example: $ and other shell expansions, a redirect other than a plain write \
        inside \(place), an option the app does not know, a write the app cannot place, deletes, sudo, keys and \
        downloads.
        """
      )
      lines.append(
        """
        The list has a few plain forms of your project's tools, such as npm test, node or python with a script in \
        \(folder), make, cargo and git. They run code from \(folder) that the app does not read. A file the agent \
        wrote can run this way, and it can change each file of yours.
        """
      )
      lines.append("Reading files never asks. git push and package installs run without asking.")
      if hasHooks {
        lines.append(
          """
          You have hooks that can ask before a tool runs. In Auto you do not see their requests for the commands \
          that Auto allows.
          """
        )
      }
    } else {
      lines.append(
        """
        The model can run any command and change any file on \(hostName) that your account can, inside and outside \
        \(folder). No command, edit or tool asks. A plan, or a request that offers Deny but not \"Allow once\", \
        still waits for you.
        """
      )
      lines.append(
        """
        This covers everything the agent asks for: shell commands, file edits, MCP tools, browser actions and the \
        agents it starts.
        """
      )
      lines.append("Commands, your hooks and your MCP servers run as you.")
      if hasHooks {
        lines.append(
          """
          You have hooks that can ask before a tool runs. In Bypass the app answers them with Allow, and you do not \
          see them.
          """
        )
      }
      lines.append(
        """
        Each call the app allows is listed in the thread as \"Allowed by bypass\". Calls the agent does not ask \
        about, such as reads, are not listed.
        """
      )
      if cards == 1 { lines.append("The open request is allowed at once.") }
      if cards > 1 { lines.append("The \(cards) open requests are allowed at once.") }
    }
    let start = startMode == .ask ? "Ask" : "\(startMode.name), your default in Settings"
    lines.append(
      """
      \(mode.name) ends when you switch back, when the Control Panel on \(hostName) restarts (quitting the app there \
      does that), or when the app cannot write its record. A new conversation starts in \(start).
      """
    )
    if isNew { lines.append(startMode.newNote) }
    return lines
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      Image(systemName: mode.icon).font(.display(.title2)).foregroundStyle(mode.tone.color).accessibilityHidden(true)
      Text("Switch to \(mode.name) in this conversation?").font(.display(.title3))
        .foregroundStyle(mode == .bypass ? Theme.danger : Theme.foreground)
        .accessibilityAddTraits(.isHeader)
      ForEach(lines, id: \.self) { Text($0).font(.ui(.subheadline)).foregroundStyle(Theme.foreground) }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}
