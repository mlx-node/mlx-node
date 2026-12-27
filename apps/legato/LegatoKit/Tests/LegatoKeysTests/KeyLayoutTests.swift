import CoreGraphics
import Testing

@testable import LegatoKeys

struct KeyLayoutTests {
  private static let fields = [
    Field(), Field(kind: .email), Field(kind: .url), Field(kind: .social), Field(kind: .search), Field(kind: .number),
    Field(kind: .decimal), Field(kind: .phone),
  ]
  private static let pages = [KeyPage.letters, .numbers, .symbols]

  private func each(_ check: (KeyLayout, String) -> Void) {
    for letters in Letters.allCases {
      for page in Self.pages {
        for field in Self.fields {
          for shape in [KeyLayout.Shape.phone, .pad] {
            for hasGlobe in [false, true] {
              check(
                KeyLayout(letters: letters, page: page, field: field, shape: shape, hasGlobe: hasGlobe),
                "\(letters) \(page) \(field.kind) \(shape) \(hasGlobe)")
            }
          }
        }
      }
    }
  }

  @Test func eachRowIsFull() {
    each { layout, name in
      #expect(layout.rows.count == 4, "\(name)")
      for row in layout.rows {
        #expect(abs(row.reduce(0) { $0 + $1.width } - layout.columns) < 0.001, "\(name)")
        #expect(row.allSatisfy { $0.width - $0.before - $0.after >= 0.5 }, "\(name)")
      }
    }
  }

  @Test func eachPageHasDeleteAndNoSignTwiceInARow() {
    each { layout, name in
      let keys = layout.rows.flatMap { $0 }
      #expect(keys.count { $0.action == .delete } == 1, "\(name)")
      for row in layout.rows {
        let texts = row.compactMap(\.text)
        #expect(Set(texts).count == texts.count, "\(name)")
      }
    }
  }

  @Test func theGlobeIsThereOnlyWhenIOSAsksForIt() {
    each { layout, name in
      let count = layout.rows.joined().count { $0.action == .globe }
      #expect(count == (name.hasSuffix("true") ? 1 : 0), "\(name)")
    }
  }

  @Test func allLettersAreThere() {
    let alphabet = Set("abcdefghijklmnopqrstuvwxyz".map(String.init))
    for letters in Letters.allCases {
      let keys = Set(KeyLayout(letters: letters).rows.joined().compactMap(\.text))
      #expect(alphabet.isSubset(of: keys))
    }
  }

  @Test func fieldsGetTheirSigns() {
    func last(_ kind: Field.Kind) -> [Key.Action] { KeyLayout(field: Field(kind: kind)).rows[3].map(\.action) }
    #expect(last(.text) == [.page(.numbers), .space, .enter])
    #expect(last(.email) == [.page(.numbers), .space, .text("@"), .text("."), .enter])
    #expect(last(.url) == [.page(.numbers), .text("."), .text("/"), .text(".com"), .enter])
    #expect(last(.social) == [.page(.numbers), .space, .text("@"), .text("#"), .enter])
    #expect(last(.number) == [.text("0"), .delete])
    #expect(KeyLayout(field: Field(kind: .decimal), decimalSeparator: ",").rows[3].first?.text == ",")
  }

  @Test func theWayBackFromTheSigns() {
    let numbers = KeyLayout(page: .numbers).rows.joined().map(\.action)
    #expect(numbers.contains(.page(.symbols)) && numbers.contains(.page(.letters)))
    let symbols = KeyLayout(page: .symbols).rows.joined().map(\.action)
    #expect(symbols.contains(.page(.numbers)) && symbols.contains(.page(.letters)))
  }

  @Test func hasTheSizeOfTheSystemKeyboard() throws {
    let frames = KeyLayout().frames(in: CGSize(width: 402, height: 216), metrics: .phone)
    let q = try #require(frames.first { $0.key.text == "q" })
    #expect(abs(q.face.width - 33.5) < 0.2)
    #expect(q.face.height == 43)
    let a = try #require(frames.first { $0.key.text == "a" })
    #expect(abs(a.face.minX - 26.4) < 0.3)
    let shift = try #require(frames.first { $0.key.action == .shift })
    #expect(abs(shift.face.width - 45.4) < 0.5)
  }

  /// The view finds the pressed key by it: an iPad has two shift keys, and an email field two "@" on one page.
  @Test func noKeyOfAPageIsTheSameAsAnother() {
    each { layout, name in
      let keys = layout.frames(in: CGSize(width: 390, height: 216), metrics: .phone).map(\.key)
      #expect(Set(keys).count == keys.count, "\(name)")
    }
  }

  @Test func noTouchIsLost() throws {
    each { layout, name in
      let size = CGSize(width: 390, height: 216)
      let frames = layout.frames(in: size, metrics: .phone)
      for x in stride(from: 0.0, through: size.width, by: 6.5) {
        for y in stride(from: 1.0, to: size.height, by: 27) {
          let hits = frames.filter { $0.touch.insetBy(dx: 0.01, dy: 0.01).contains(CGPoint(x: x, y: y)) }
          #expect(hits.count <= 1, "\(name)")
          #expect(frames.index(at: CGPoint(x: x, y: y)) != nil, "\(name)")
        }
      }
    }
    let frames = KeyLayout().frames(in: CGSize(width: 390, height: 216), metrics: .phone)
    // The edges beside a short row belong to its end keys, and a touch above the keys to the first row.
    #expect(frames[try #require(frames.index(at: CGPoint(x: 1, y: 80)))].key.text == "a")
    #expect(frames[try #require(frames.index(at: CGPoint(x: 389, y: 80)))].key.text == "l")
    #expect(frames[try #require(frames.index(at: CGPoint(x: 5, y: -9)))].key.text == "q")
  }
}

struct AlternativesTests {
  @Test func theKeyItselfComesFirst() {
    #expect(Alternatives.of("e").prefix(3) == ["e", "é", "è"])
    #expect(Alternatives.of("E").prefix(3) == ["E", "É", "È"])
    #expect(Alternatives.of("$") == ["$", "€", "£", "¥", "₩", "¢", "₹"])
    #expect(Alternatives.of("-") == ["-", "–", "—", "•"])
    #expect(Alternatives.of("\"").contains("“"))
    #expect(Alternatives.of("q").isEmpty)
  }

  @Test func theLayoutDecidesTheNextOne() {
    #expect(Alternatives.of("a", letters: .qwertz)[1] == "ä")
    #expect(Alternatives.of("A", letters: .qwertz)[1] == "Ä")
    #expect(Alternatives.of("a", letters: .azerty)[1] == "à")
    #expect(Alternatives.of("o", letters: .spanish)[1] == "ó")
  }

  @Test func eachOneIsOneLetter() {
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" {
      let all = Alternatives.of(String(letter))
      #expect(all.allSatisfy { $0.count == 1 })
      #expect(Set(all).count == all.count)
    }
  }
}

struct FieldTests {
  @Test func readsOnlyFieldsForWriting() {
    #expect(Field().isChecked && Field(kind: .social).isChecked)
    for kind in [Field.Kind.email, .url, .search, .number, .decimal, .phone] {
      #expect(!Field(kind: kind).isChecked && !Field(kind: kind).corrects)
    }
    #expect(!Field(isPrivate: true).isChecked)
    #expect(!Field(returnKey: .search).isChecked)
    #expect(Field(returnKey: .send).isChecked)
    #expect(!Field(refusesSpelling: true).isChecked)
    #expect(Field(refusesCorrection: true).isChecked && !Field(refusesCorrection: true).corrects)
  }

  @Test func aNamedContentIsPrivate() {
    #expect(!Field.isPrivate(contentType: nil) && !Field.isPrivate(contentType: ""))
    #expect(Field.isPrivate(contentType: "one-time-code") && Field.isPrivate(contentType: "username"))
  }
}
