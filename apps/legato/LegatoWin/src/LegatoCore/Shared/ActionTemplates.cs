using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>Actions to start from, and the signs that a person can give to one.</summary>
public static class ActionTemplates
{
    public static IReadOnlyList<WritingAction> All { get; } =
    [
        new WritingAction(
            Id: "no",
            Name: "Reply politely no",
            Symbol: "hand.raised",
            Instruction: "The text is a request that I got. Write my answer: a short and friendly no. Thank the person, give no reason " +
                         "that is not in the text, and offer nothing.",
            Keyword: "/no"),
        new WritingAction(
            Id: "points",
            Name: "As bullet points",
            Symbol: "list.bullet",
            Instruction: "Turn the text into bullet points. One point has one fact or one task, in at most 15 words. Keep the names, the " +
                         "dates and the numbers.",
            Keyword: "/points"),
        new WritingAction(
            Id: "request",
            Name: "Add a clear request",
            Symbol: "arrow.turn.down.right",
            Instruction: "Keep the text as it is. Add one last sentence that says what I need from the reader and by when. Take both " +
                         "from the text. When there is no date, ask for an answer without one.",
            Keyword: "/ask"),
        new WritingAction(
            Id: "team",
            Name: "In the voice of my team",
            Symbol: "person.2",
            Instruction: "Rewrite the text in the voice of my team: short sentences, plain words, \"we\" and \"you\", no exclamation marks. " +
                         "Say first what it means for the reader.",
            Keyword: "/team")
    ];

    /// <summary>Fitting signs for an action, in groups that lie near each other in meaning.</summary>
    public static IReadOnlyList<string> Symbols { get; } =
    [
        "wand.and.stars", "sparkles", "pencil", "pencil.and.scribble", "highlighter", "eraser", "scissors",
        "text.alignleft", "text.quote", "list.bullet", "list.number", "checklist", "textformat",
        "textformat.abc", "character.book.closed", "translate", "globe", "book", "graduationcap", "lightbulb",
        "briefcase", "building.2", "person", "person.2", "person.wave.2", "bubble.left", "bubble.left.and.bubble.right",
        "envelope", "paperplane", "phone", "face.smiling", "heart", "hand.thumbsup", "hand.raised", "hands.clap", "bolt",
        "flame", "leaf", "megaphone", "waveform", "questionmark.circle", "exclamationmark.bubble", "arrow.turn.down.right",
        "arrow.down.right.and.arrow.up.left", "calendar", "clock", "cart", "number"
    ];
}
