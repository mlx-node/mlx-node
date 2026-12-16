import PortatoKit
import SwiftUI

/// An email that the agent drafted. Only a person can send it. The rules come from
/// `packages/dashboard/ui/src/lib/gmail-tools.ts`.
struct MailAsk: Equatable {
  var call: String
  var to: String
  var cc: String
  var subject: String
  var body: String
  var threadId: String?
  /// The account that the host fixed; nil when the person picks it.
  var from: String?

  init?(_ tool: ToolCall) {
    let (name, input) = ToolLabel.unwrap(tool)
    guard name == "mlx_gmail__gmail_draft", !tool.isRunning, !tool.isFailed, tool.blocked == nil,
      let to = input.to.string, let subject = input.subject.string, let body = input.body.string
    else { return nil }
    let lines = (tool.output ?? "").split(separator: "\n", omittingEmptySubsequences: false)
    if lines.first?.hasPrefix("GMAIL_ERROR") == true { return nil }
    call = tool.id
    self.to = to
    self.subject = subject
    self.body = body
    cc = input.cc.string ?? ""
    threadId = input.threadId.string
    if lines.count == 3, lines[0] == "GMAIL_DRAFT shown", lines[1].hasPrefix("from: ") {
      from = String(lines[1].dropFirst(6))
    }
  }
}

/// What the person changed on one draft.
@Observable
final class MailEdit {
  enum Phase: Equatable { case editing, counting(until: Date), sending, discarding, reopening }
  var to: String
  var cc: String
  var subject: String
  var body: String
  var picked: String?
  var phase = Phase.editing
  var problem: String?
  /// Send had no clear answer, so the email can be out.
  var isUnknown = false

  init(_ mail: MailAsk) {
    to = mail.to
    cc = mail.cc
    subject = mail.subject
    body = mail.body
  }
}

struct MailCard: View {
  let mail: MailAsk
  let context: ThreadContext
  @Environment(\.gmail) private var gmail
  @Environment(Navigator.self) private var navigator
  private var store: ThreadStore { context.store }
  private var edit: MailEdit { navigator.edit(mail, in: store.id) }
  private var record: MailRecord? { store.mail?[mail.call] }

  /// Accounts that can send; without one, the connected ones.
  private var choices: [String] {
    let connected = (gmail?.accounts ?? []).filter(\.isConnected)
    let able = connected.filter(\.canSend)
    return (able.isEmpty ? connected : able).map(\.email)
  }
  private var account: String? { mail.from ?? edit.picked ?? (choices.count == 1 ? choices[0] : nil) }

  private var blocked: String? {
    guard let gmail else { return nil }
    guard let account else {
      return choices.isEmpty ? "Gmail is not connected. Connect Gmail on the computer to send this draft." : nil
    }
    guard let held = gmail.accounts.first(where: { $0.email == account }) else {
      return "\(account) is not connected. Connect it on the computer to send this draft."
    }
    if !held.isConnected { return "Gmail access ended for \(account). Connect again on the computer to send this draft." }
    return held.canSend ? nil : "Portato can only read \(account). Allow sending on the computer to send this draft."
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "envelope").iconColumn(20).foregroundStyle(Theme.secondary).accessibilityHidden(true)
        Text(mail.threadId == nil ? "Draft email" : "Draft reply").font(.ui(.subheadline, .medium))
        Spacer(minLength: 8)
        StateBadge(text: badge.text, tone: badge.tone)
      }
      if let record, record.state != .unknown { done(record) } else if isUnknown { unknown } else { editor }
    }
    .padding(14)
    .card(radius: Theme.panelRadius)
    .motion(Motion.smooth, value: edit.phase)
    .motion(Motion.smooth, value: record)
    .task { if store.mail == nil { await store.refreshMail() } }
    .onChange(of: gmail?.sendsEnded) { Task { await store.refreshMail() } }
    .sensoryFeedback(.success, trigger: record?.state == .sent) { _, isSent in isSent }
    .sensoryFeedback(.error, trigger: edit.problem) { _, problem in problem != nil }
  }

  private var isUnknown: Bool { record?.state == .unknown || (record == nil && edit.isUnknown) }

  private var badge: (text: String, tone: Tone) {
    if isUnknown { return ("Not confirmed", .warning) }
    switch record?.state {
    case .sent: return ("Sent", .success)
    case .discarded: return ("Discarded", .neutral)
    case .sending: return ("Sending", .info)
    case .unknown, nil: break
    }
    switch edit.phase {
    case .counting, .sending: return ("Sending", .info)
    default: return ("Not sent", .warning)
    }
  }

  // MARK: After an answer

  private func done(_ record: MailRecord) -> some View {
    VStack(alignment: .leading, spacing: 12) {
      still(
        from: record.account, to: record.to ?? edit.to, cc: record.cc ?? edit.cc, subject: record.subject ?? edit.subject,
        text: record.body ?? edit.body
      )
      .opacity(record.state == .discarded ? 0.6 : 1)
      Text(
        record.state == .sent
          ? "Sent to \(PlainText.oneLine(record.to ?? edit.to)) · \(record.at.formatted(date: .omitted, time: .shortened))"
          : record.state == .sending ? "Sending…" : "Discarded. Nothing was sent."
      )
      .font(.ui(.footnote)).foregroundStyle(record.state == .sent ? Theme.success : Theme.secondary)
    }
  }

  private var unknown: some View {
    VStack(alignment: .leading, spacing: 12) {
      ProblemLine(
        text: "Portato cannot tell whether Gmail sent this. Look in your Sent mail before you send it again.",
        tone: .warning)
      if let problem = edit.problem { ProblemLine(text: problem) }
      still(
        from: record?.account ?? account, to: record?.to ?? edit.to, cc: record?.cc ?? edit.cc,
        subject: record?.subject ?? edit.subject, text: record?.body ?? edit.body)
      if record == nil {
        AsyncButton("Check again") { if await store.refreshMail() { edit.isUnknown = false } }
          .buttonStyle(.portato(.secondary))
      } else {
        AsyncButton("Mark as not sent") { await reopen() }.buttonStyle(.portato(.secondary))
      }
    }
  }

  private func still(from: String?, to: String, cc: String, subject: String, text: String) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      if let from { line("From", from) }
      line("To", to)
      if !cc.allSatisfy(\.isWhitespace) { line("Cc", cc) }
      line("Subject", subject)
      Text(PlainText.visible(text)).font(.ui(.subheadline)).lineSpacing(3).textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading).padding(12).well()
    }
  }

  private func line(_ name: String, _ value: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Text(name).foregroundStyle(Theme.tertiary).frame(minWidth: 56, alignment: .leading)
      Text(PlainText.oneLine(value)).frame(maxWidth: .infinity, alignment: .leading)
    }
    .font(.ui(.footnote))
    .accessibilityElement(children: .combine)
  }

  // MARK: The draft

  private var isFixed: Bool { edit.phase != .editing }
  private var hasTo: Bool { !edit.to.allSatisfy(\.isWhitespace) }

  private var editor: some View {
    @Bindable var edit = edit
    return VStack(alignment: .leading, spacing: 12) {
      VStack(spacing: 0) {
        if mail.from == nil, choices.count > 1 {
          field("From") {
            Menu {
              Picker("From", selection: $edit.picked) {
                ForEach(choices, id: \.self) { Text($0).tag(Optional($0)) }
              }
            } label: {
              HStack(spacing: 4) {
                Text(edit.picked ?? "Choose an account")
                  .foregroundStyle(edit.picked == nil ? Theme.tertiary : Theme.foreground)
                Image(systemName: "chevron.down").font(.ui(.caption2)).foregroundStyle(Theme.tertiary)
                Spacer(minLength: 0)
              }
              .frame(minHeight: 44).contentShape(.rect)
            }
          }
        } else if let account {
          field("From") { Text(account).lineLimit(1).frame(maxWidth: .infinity, alignment: .leading) }
        }
        field("To") { input("To", $edit.to).keyboardType(.emailAddress) }
        field("Cc") { input("Cc", $edit.cc).keyboardType(.emailAddress) }
        field("Subject") { input("Subject", $edit.subject) }
        TextField("Message", text: $edit.body, axis: .vertical)
          .font(.ui(.subheadline)).lineSpacing(3).lineLimit(3...14)
          .padding(12)
      }
      .well()
      .disabled(isFixed)
      .opacity(isFixed ? 0.6 : 1)
      if let blocked { ProblemLine(text: blocked, tone: .warning) }
      if let problem = edit.problem { ProblemLine(text: problem) }
      actions
      if edit.phase == .editing {
        Text(
          store.mail == nil
            ? "Portato checks whether this email went out."
            : !hasTo
            ? "Add an address in To."
            : account == nil && choices.count > 1 ? "Choose the account to send from." : "Only you can send this."
        )
        .font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
      }
    }
  }

  private func field(_ name: String, @ViewBuilder _ content: () -> some View) -> some View {
    HStack(spacing: 10) {
      Text(name).foregroundStyle(Theme.tertiary).frame(minWidth: 56, alignment: .leading)
      content()
    }
    .font(.ui(.subheadline))
    .padding(.horizontal, 12)
    .frame(minHeight: 44)
    .overlay(alignment: .bottom) { Theme.border.frame(height: 1) }
  }

  private func input(_ name: String, _ text: Binding<String>) -> some View {
    TextField("", text: text).textInputAutocapitalization(name == "Subject" ? .sentences : .never)
      .autocorrectionDisabled(name != "Subject").accessibilityLabel(name).frame(minHeight: 44)
  }

  @ViewBuilder private var actions: some View {
    switch edit.phase {
    case .counting(let until):
      HStack(spacing: 12) {
        TimelineView(.periodic(from: .now, by: 0.25)) { time in
          Text("Sending in \(max(1, Int(until.timeIntervalSince(time.date).rounded(.up)))) s")
            .font(.ui(.subheadline)).monospacedDigit().contentTransition(.numericText())
        }
        Spacer()
        Button("Undo") { edit.phase = .editing }.buttonStyle(.portato(.secondary, wide: false))
      }
      .task(id: until) {
        try? await Task.sleep(for: .seconds(max(0, until.timeIntervalSinceNow)))
        guard edit.phase == .counting(until: until) else { return }
        // The card left the screen, or the phone slept through the end: nothing goes out, and the draft stays.
        if Task.isCancelled || until.timeIntervalSinceNow < -3 { edit.phase = .editing } else { send() }
      }
    case .sending:
      HStack(spacing: 10) {
        Spinner()
        Text("Sending…").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
      .frame(minHeight: 44)
    default:
      HStack(spacing: 12) {
        AsyncButton("Discard") { await discard() }.buttonStyle(.portato(.secondary))
        Button(edit.problem == nil ? "Send" : "Try again") {
          edit.problem = nil
          edit.phase = .counting(until: .now + 5)
        }
        .buttonStyle(.portato())
        .disabled(blocked != nil || !hasTo || account == nil || edit.phase != .editing || store.mail == nil)
      }
    }
  }

  private func send() {
    guard let account else { return edit.phase = .editing }
    let edit = edit, store = store, call = mail.call
    let draft = MailDraft(
      account: account, to: edit.to, cc: edit.cc, subject: edit.subject, body: edit.body, threadId: mail.threadId)
    edit.phase = .sending
    // Not a task of the card: once it started, it must hear the answer.
    Task {
      do throws(RemoteError) {
        try await store.sendMail(call, draft)
      } catch {
        let isRead = await store.refreshMail()
        switch error {
        case .refused(_, _, "delivery-unknown", _), .unknownOutcome, .timeout:
          edit.isUnknown = !isRead
          if isRead, store.mail?[call] == nil { edit.problem = "Not sent. The draft is kept." }
        default: edit.problem = "Not sent. \(error.message) The draft is kept."
        }
      }
      edit.phase = .editing
    }
  }

  private func discard() async {
    edit.phase = .discarding
    do throws(RemoteError) {
      try await store.discardMail(mail.call)
      edit.problem = nil
    } catch {
      edit.problem = "The draft could not be discarded. Try again."
      await store.refreshMail()
    }
    edit.phase = .editing
  }

  private func reopen() async {
    let record = record
    do throws(RemoteError) {
      try await store.markMailNotSent(mail.call)
      if let record {
        edit.to = record.to ?? edit.to
        edit.cc = record.cc ?? edit.cc
        edit.subject = record.subject ?? edit.subject
        edit.body = record.body ?? edit.body
        edit.picked = record.account
      }
      edit.isUnknown = false
      edit.problem = nil
    } catch {
      edit.problem = "The draft could not be opened again. Try again."
      await store.refreshMail()
    }
  }
}

extension EnvironmentValues {
  /// Gmail on the open host.
  @Entry var gmail: GmailState?
}
