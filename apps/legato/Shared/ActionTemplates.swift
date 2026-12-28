import LegatoKit

/// Actions to start from, and the signs that a person can give to one.
enum ActionTemplates {
  static let all: [WritingAction] = [
    WritingAction(
      id: "no", name: "Reply politely no", symbol: "hand.raised",
      instruction: """
        The text is a request that I got. Write my answer: a short and friendly no. Thank the person, give no reason \
        that is not in the text, and offer nothing.
        """, keyword: "/no"),
    WritingAction(
      id: "points", name: "As bullet points", symbol: "list.bullet",
      instruction: """
        Turn the text into bullet points. One point has one fact or one task, in at most 15 words. Keep the names, the \
        dates and the numbers.
        """, keyword: "/points"),
    WritingAction(
      id: "request", name: "Add a clear request", symbol: "arrow.turn.down.right",
      instruction: """
        Keep the text as it is. Add one last sentence that says what I need from the reader and by when. Take both \
        from the text. When there is no date, ask for an answer without one.
        """, keyword: "/ask"),
    WritingAction(
      id: "team", name: "In the voice of my team", symbol: "person.2",
      instruction: """
        Rewrite the text in the voice of my team: short sentences, plain words, "we" and "you", no exclamation marks. \
        Say first what it means for the reader.
        """, keyword: "/team"),
  ]

  /// Fitting signs for an action, in groups that lie near each other in meaning.
  static let symbols = [
    "wand.and.stars", "sparkles", "pencil", "pencil.and.scribble", "highlighter", "eraser", "scissors",
    "text.alignleft", "text.quote", "list.bullet", "list.number", "checklist", "textformat",
    "textformat.abc", "character.book.closed", "translate", "globe", "book", "graduationcap", "lightbulb",
    "briefcase", "building.2", "person", "person.2", "person.wave.2", "bubble.left", "bubble.left.and.bubble.right",
    "envelope", "paperplane", "phone", "face.smiling", "heart", "hand.thumbsup", "hand.raised", "hands.clap", "bolt",
    "flame", "leaf", "megaphone", "waveform", "questionmark.circle", "exclamationmark.bubble", "arrow.turn.down.right",
    "arrow.down.right.and.arrow.up.left", "calendar", "clock", "cart", "number",
  ]
}
