import CryptoKit
import Foundation
import Testing
import UserNotifications

@testable import PortatoKit
@testable import PortatoPush

struct PushNoticeTests {
  private let key = PushKey(host: Vectors.pushHost, bytes: Data(base64url: Vectors.pushKey) ?? Data())
  private let other = PushKey(host: "ffeeddccbbaa99887766554433221100", bytes: Data(repeating: 7, count: 32))

  private func seal(_ words: JSON, _ key: PushKey) throws -> String {
    let box = try AES.GCM.seal(
      words.encodedData() + Data(repeating: UInt8(ascii: " "), count: 80), using: SymmetricKey(data: key.bytes),
      authenticating: Data("portato-push-1:\(key.host)".utf8))
    return try #require(box.combined).base64url
  }

  private func pushed(_ sealed: String) -> UNMutableNotificationContent {
    let content = UNMutableNotificationContent()
    (content.title, content.body) = ("Portato", "Your computer needs you.")
    content.userInfo = ["aps": ["mutable-content": 1], "p": sealed]
    return content
  }

  @Test func opensTheVector() throws {
    #expect(key.bytes.count == 32)
    let words = try #require(PushWords(sealed: Vectors.pushSealed, key: key))
    #expect(words.op == .show && words.id == Vectors.pushId && words.subject == Vectors.pushSubject)
    #expect(words.kind == "permission" && words.mode == "work" && words.needsPerson == true)
    #expect(words.title == "Fix the café menu" && words.body == "Wants to run a command." && words.host == "Studio")
  }

  @Test func refusesWhatDoesNotFit() throws {
    #expect(PushWords(sealed: Vectors.pushSealed, key: PushKey(host: key.host, bytes: other.bytes)) == nil)
    #expect(PushWords(sealed: Vectors.pushSealed, key: PushKey(host: other.host, bytes: key.bytes)) == nil)
    var data = try #require(Data(base64url: Vectors.pushSealed))
    data[40] ^= 1
    #expect(PushWords(sealed: data.base64url, key: key) == nil)
    #expect(PushWords(sealed: "", key: key) == nil && PushWords(sealed: "not base64!", key: key) == nil)
    let later = try seal(["v": 2, "op": "show", "id": "i", "subject": "s"], key)
    #expect(PushWords(sealed: later, key: key) == nil)
  }

  @Test func tag() { #expect(key.tag(Vectors.pushSubject) == Vectors.pushTag) }

  @Test func aRequestGetsTheWordsOfTheComputer() {
    let content = PushNotice.fill(pushed(Vectors.pushSealed), keys: [key])
    #expect(content.title == "Fix the café menu" && content.body == "Wants to run a command.")
    #expect(content.subtitle.isEmpty)
    #expect(content.threadIdentifier == Vectors.pushHost && content.categoryIdentifier == "request")
    #expect(
      content.userInfo as? [String: String] == [
        "host": Vectors.pushHost, "subject": Vectors.pushSubject, "id": Vectors.pushId, "kind": "permission",
        "mode": "work",
      ])
  }

  @Test func twoComputersShowTheName() {
    let content = PushNotice.fill(pushed(Vectors.pushSealed), keys: [other, key])
    #expect(content.subtitle == "Studio" && content.threadIdentifier == Vectors.pushHost)
  }

  @Test func withoutAKeyTheWordsStay() {
    for keys in [[], [other]] {
      let content = PushNotice.fill(pushed(Vectors.pushSealed), keys: keys)
      #expect(content.title == "Portato" && content.body == "Your computer needs you.")
      #expect(content.categoryIdentifier.isEmpty && content.userInfo["p"] as? String == Vectors.pushSealed)
    }
  }

  @Test func anEndAndAClear() throws {
    let end = try seal(
      [
        "v": 1, "op": "show", "id": "i", "subject": "images", "kind": "picture", "mode": nil, "needsPerson": false,
        "title": "Images", "body": "Your picture is ready.", "host": "Studio", "at": 1,
      ], key)
    let done = PushNotice.fill(pushed(end), keys: [key])
    #expect(done.title == "Images" && done.body == "Your picture is ready." && done.categoryIdentifier == "end")
    #expect(done.userInfo["mode"] == nil)

    let clear = try seal(["v": 1, "op": "clear", "id": "i", "subject": "images", "host": "Studio"], key)
    let gone = pushed(clear)
    gone.body = "This no longer waits for you."
    let cleared = PushNotice.fill(gone, keys: [key, other])
    #expect(cleared.title == "Portato" && cleared.body == "This no longer waits for you." && cleared.subtitle.isEmpty)
    #expect(cleared.categoryIdentifier == "clear")
  }

  private func told(
    _ subject: String, op: String = "show", title: String = "Reminder", body: String = "Call the school"
  ) throws -> UNNotificationContent {
    let words: JSON = [
      "v": 1, "op": .string(op), "id": "i", "subject": .string(subject), "kind": "tell", "mode": nil, "needsPerson": true,
      "title": .string(title), "body": .string(body), "host": "Studio", "at": 1,
    ]
    return PushNotice.fill(pushed(try seal(words, key)), keys: [key])
  }

  /// Its category gives it the buttons, although it also needs the person as a request does.
  @Test func aMessageOfPersonal() throws {
    let content = try told("tell:m_7")
    #expect(content.categoryIdentifier == "tell" && content.title == "Reminder" && content.body == "Call the school")
    let notice = try #require(PushNotice(content.userInfo, category: content.categoryIdentifier, keys: []))
    #expect(notice.messageId == "m_7" && notice.isPersonal)
    // Several of one night have no buttons.
    let held = try told("tell:held")
    #expect(held.categoryIdentifier == "tells")
    let many = try #require(PushNotice(held.userInfo, category: held.categoryIdentifier, keys: []))
    #expect(many.messageId == nil && many.isPersonal)
    #expect(try told("tell:m_7", op: "clear").categoryIdentifier == "clear")
    // A reminder on time has only its title.
    let reminder = try told("tell:m_7", title: "Call the school", body: "")
    #expect(reminder.title == "Call the school" && reminder.body == "Reminder")
  }

  /// The id goes into the path of a route.
  @Test func anIdOfAMessageIsNoPath() {
    for id in ["", "../state", "a/b", "a?b", "a b", "\u{e9}", "\u{661}", String(repeating: "a", count: 65)] {
      let notice = PushNotice(host: "h", subject: "tell:\(id)", id: "i", role: .tell)
      #expect(notice.messageId == nil, "\(id)")
    }
  }

  @Test func whenAMessageOfPersonalIsOver() {
    func state(_ unread: [String]) -> PersonalState { PersonalState(["unread": .array(unread.map(JSON.string))]) }
    func notice(_ subject: String, _ role: PushNotice.Role) -> PushNotice {
      PushNotice(host: "h", subject: subject, id: "i", role: role)
    }
    let one = notice("tell:m", .tell), night = notice("tell:held", .tells), end = notice("personal", .end)
    #expect(!one.isOver(in: state(["m"])) && one.isOver(in: state(["o"])) && one.isOver(in: state([])))
    #expect(!night.isOver(in: state(["o"])) && night.isOver(in: state([])))
    #expect(!end.isOver(in: state([])))
    // The list ends at 50, so an older message can still be unread.
    #expect(!one.isOver(in: state((0..<50).map { "n\($0)" })))
  }

  /// The computer sends every message of Personal, also while its thread is on this screen.
  @Test func whatShowsWhileTheAppIsOpen() {
    func showing(_ role: PushNotice.Role, _ isSeen: Bool, isUrgent: Bool = false) -> PushShowing {
      PushNotice(host: "h", subject: "tell:m", id: "i", role: role).showing(isSeen: isSeen, isUrgent: isUrgent)
    }
    #expect(showing(.tell, false) == .banner && showing(.tells, false) == .banner)
    #expect(showing(.tell, false, isUrgent: true) == .banner && showing(.tell, true, isUrgent: true) == .sound)
    #expect(showing(.tell, true) == .nothing && showing(.tells, true) == .nothing)
    #expect(showing(.request, false) == .banner && showing(.request, true) == .nothing)
    #expect(showing(.end, false) == .list && showing(.end, true) == .nothing && showing(.clear, false) == .nothing)
  }

  @Test func readsAPayloadAndAFilledNotificationAlike() throws {
    let raw = try #require(PushNotice(pushed(Vectors.pushSealed).userInfo, keys: [key]))
    #expect(
      raw
        == PushNotice(
          host: Vectors.pushHost, subject: Vectors.pushSubject, id: Vectors.pushId, kind: "permission", mode: "work",
          role: .request))
    let filled = PushNotice.fill(pushed(Vectors.pushSealed), keys: [key])
    #expect(PushNotice(filled.userInfo, category: filled.categoryIdentifier, keys: []) == raw)
    #expect(PushNotice(["p": Vectors.pushSealed], keys: [other]) == nil && PushNotice([:], keys: [key]) == nil)
  }

  @Test func whenARequestIsOver() {
    func state(_ busy: Bool, _ waiting: Bool) -> HostState {
      HostState(["active": [["conversationId": "c", "mode": "work", "busy": .bool(busy), "waiting": .bool(waiting)]]])
    }
    func notice(_ kind: String, _ role: PushNotice.Role) -> PushNotice {
      PushNotice(host: "h", subject: "c", id: "i", kind: kind, role: role)
    }
    let request = notice("permission", .request), stuck = notice("stuck", .request), done = notice("done", .end)
    #expect(!request.isOver(in: state(true, true)) && request.isOver(in: state(true, false)))
    #expect(request.isOver(in: HostState([:])))
    #expect(!stuck.isOver(in: HostState([:])) && !stuck.isOver(in: state(false, false)))
    #expect(stuck.isOver(in: state(true, false)))
    #expect(!done.isOver(in: HostState([:])) && notice("", .clear).isOver(in: state(true, true)))
  }
}
