import PortatoKit
import SwiftUI

/// What the cards and rows of Personal do. Like ``ThreadContext`` it is not observed; the store is.
final class PersonalActions {
  let session: HostSession
  let notice = Notice()
  /// Puts the cursor in the message box, with what the message is about above it.
  var ask: (PersonalSubject) -> Void = { _ in }
  /// Opens the small editor for the title and the time of a job.
  var edit: (PersonalJob) -> Void = { _ in }
  var openMessage: (String) -> Void = { _ in }
  var openJob: (String) -> Void = { _ in }

  init(session: HostSession) { self.session = session }

  var store: PersonalStore { session.personal }

  /// See ``ThreadContext/disconnect()``.
  func disconnect() {
    ask = { _ in }
    edit = { _ in }
    openMessage = { _ in }
    openJob = { _ in }
  }

  // MARK: Messages

  func answer(_ message: PersonalMessage, _ answer: MessageAnswer) async {
    await notice.run { () throws(RemoteError) in
      let delivery = try await store.answer(message.id, answer)
      if delivery == .waits {
        notice.say("\(session.host.name) gets this with the next connection.")
      } else if answer == .quieter {
        notice.say("Its news comes in the brief from now on.", .success, button: "Undo") { [self] in
          tellAgain(message.jobId)
        }
      }
    }
  }

  private func tellAgain(_ job: String?) {
    guard let job else { return }
    act("It still goes to the brief.") { [store] () throws(RemoteError) in try await store.tellAgain(job) }
  }

  func finish(_ ids: [String]) async {
    let isDone = await notice.run { [store] () throws(RemoteError) in try await store.finish(ids) }
    if isDone { notice.say("\(Formats.counted(ids.count, "message is", "messages are")) done.", .success) }
  }

  // MARK: Jobs

  func accept(_ job: PersonalJob, _ isAccepted: Bool) async {
    await notice.run { [store] () throws(RemoteError) in try await store.answer(proposal: job, accept: isAccepted) }
  }

  func delete(_ job: PersonalJob) async -> Bool {
    let title = PlainText.wordsLine(job.title)
    let isGone = await notice.run { [store] () throws(RemoteError) in try await store.delete(job: job.id) }
    if isGone {
      notice.say("Deleted “\(PlainText.cutMiddle(title, to: 40))”.", button: "Undo") { [self] in
        act("It was not put back.") { [store] () throws(RemoteError) in try await store.restore(job: job.id) }
      }
    }
    return isGone
  }

  // MARK: Notes

  func undo(_ change: Int) async {
    await notice.run("The note did not change.") { [store] () throws(RemoteError) in try await store.undo(change: change) }
  }

  func delete(_ note: PersonalNote) async {
    var change: Int?
    let isGone = await notice.run { [store] () throws(RemoteError) in change = try await store.delete(note: note.id) }
    guard isGone else { return }
    guard let change else { return notice.say("The note is deleted.") }
    notice.say("The note is deleted.", button: "Undo") { [self] in Task { await undo(change) } }
  }

  private func act(_ lead: String, _ action: @escaping () async throws(RemoteError) -> Void) {
    Task { await notice.run(lead, action) }
  }
}
