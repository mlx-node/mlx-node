using LegatoCore.Model;

namespace LegatoCore.Prompts;

/// <summary>The instructions that ship with the app.</summary>
public static class DefaultActions
{
    public static IReadOnlyList<WritingAction> Defaults { get; } =
        ActionBuiltinExtensions.All.Select(Standard).ToArray();

    /// <summary>The action as it ships, for "Reset".</summary>
    public static WritingAction Standard(ActionBuiltin builtin) => builtin switch
    {
        ActionBuiltin.Improve => Make(
            builtin, "Improve", "wand.and.stars", "/fix",
            "Make the text clear and natural to read. Fix what is clumsy, repeated or hard to follow. Keep the tone, the " +
            "level of politeness and about the same length. When a sentence is good, leave it."),

        ActionBuiltin.Shorten => Make(
            builtin, "Shorten", "arrow.down.right.and.arrow.up.left", "/short",
            "Make the text clearly shorter, about two thirds as long or less. Drop repetition, filler and hedging, and " +
            "find the shorter way to say each thing. Keep each fact, time, number and request."),

        ActionBuiltin.Friendly => Make(
            builtin, "Friendly", "face.smiling", "/friendly",
            "Make the text sound warmer, as to a colleague or a neighbor that the person likes. The warmth comes only from " +
            "softer and more natural wording of the sentences that are there. Praise, complaints, deadlines and apologies " +
            "stay as strong as they are: \"ok\" does not become \"great\". Keep the way the reader is addressed, such as Sie, " +
            "Lei, usted or 您."),

        ActionBuiltin.Formal => Make(
            builtin, "Professional", "briefcase", "/formal",
            "Make the text sound professional and polite, as to a customer or a manager. Use full sentences and no slang. " +
            "Keep it plain, with the same number of sentences and about the same length. A complaint stays as clear as it " +
            "is."),

        ActionBuiltin.Confident => Make(
            builtin, "Confident", "bolt", "/direct",
            "Make the text confident and direct. Drop apologies that are not needed, hedging such as \"just\", \"maybe\" and \"I " +
            "think\", and weak openings. Stay polite: a question stays a question, and nothing gets more urgent. Do not " +
            "claim or demand more than the person does."),

        ActionBuiltin.Simple => Make(
            builtin, "Simplify", "text.alignleft", "/simple",
            "Say the same in common words and short sentences, so that a person who learns the language understands it at " +
            "once. Keep each fact, day and time, and keep it natural."),

        ActionBuiltin.Write => Make(
            builtin, "Write from notes", "list.bullet.rectangle", "/write",
            "The text is rough notes. Write the message that the person means, ready to send. Use only what is in the " +
            "notes, and keep it as short as the notes allow."),

        ActionBuiltin.Translate => Make(
            builtin, "Translate", "translate", "/translate",
            "Translate the text into {language}. Write what a native speaker would write in the same situation, with the " +
            "same tone and level of politeness. Keep brands, code and links."),

        ActionBuiltin.Tone => Make(
            builtin, "How it sounds", "waveform", "/tone",
            "Say how the text sounds to the person who gets it, in at most 40 words: first the tone in one to three words, " +
            "then what gives that impression. When something can hurt or confuse the reader, name the words and give a " +
            "better wording for them.",
            ActionResult.Note),

        ActionBuiltin.Explain => Make(
            builtin, "Explain", "lightbulb", null,
            "Explain what the text means, in at most 90 words, or 160 characters of Chinese or Japanese. Say its point " +
            "first, in one or two sentences. Then explain only the words, names, short forms, sayings and hints that a " +
            "reader can miss. For a short and clear text, the point is enough.",
            ActionResult.Note),

        ActionBuiltin.Define => Make(
            builtin, "Define", "character.book.closed", null,
            "Define the word as a dictionary for learners does: the word with how to say it and its kind, then what it " +
            "means here, then two short examples. Each of them has a line of its own, and all together has at most 60 words.",
            ActionResult.Note),

        _ => throw new ArgumentOutOfRangeException(nameof(builtin), builtin, null)
    };

    private static WritingAction Make(
        ActionBuiltin builtin,
        string name,
        string symbol,
        string? keyword,
        string instruction,
        ActionResult result = ActionResult.Replace) =>
        new(builtin.ToRawValue(), name, symbol, instruction, keyword, result, IsOn: true);
}
