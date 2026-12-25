import LegatoKit
import Testing

@Test func eachActionForWritingShipsWithAKeywordOfItsOwn() {
  let keywords = WritingAction.defaults.filter { !$0.isForReading }.map(\.keyword)
  #expect(!keywords.contains(nil) && Set(keywords).count == keywords.count)
  // They have no place in the keyboard.
  #expect(WritingAction.defaults.filter(\.isForReading).allSatisfy { $0.keyword == nil && $0.result == .note })
  #expect(!WritingAction.defaults.contains { $0.isForReading && $0.isOfferedForWriting })
}
