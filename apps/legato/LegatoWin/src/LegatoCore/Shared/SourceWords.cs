using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class SourceWords
{
    public const string ClipboardWords =
        "Legato cannot put back what you copied last, so it did not use the clipboard.";

    public static bool IsOwn(this AnswerSource source) => source.Provider == Provider.Portato;

    public static string Symbol(this AnswerSource source) => source.IsOwn() ? "desktopcomputer" : "cloud";

    /// <summary>The model, and where it is.</summary>
    public static string Words(this AnswerSource source)
    {
        var name = !string.IsNullOrEmpty(source.Model) ? source.Model : source.Provider.DisplayName();
        if (!source.IsOwn()) return $"{name}, {source.Provider.Company()}";
        if (source.Computer is null) return $"{name}, this PC";
        return source.IsByWayOfThisDevice
            ? $"{name}, by way of {source.Computer}"
            : $"{name}, {source.Computer}";
    }

    /// <summary>For screen readers and tooltip text.</summary>
    public static string Sentence(this AnswerSource source)
    {
        if (!source.IsOwn()) return $"{source.Provider.Company()} got your text";
        return source.Computer is not null
            ? $"Your text went to {source.Computer}"
            : "Your text stayed on this PC";
    }

    public static (string Text, Tone Tone) Words(this ReplaceOutcome outcome, string? app)
    {
        var place = app is not null ? $" in {app}" : "";
        return outcome switch
        {
            ReplaceOutcome.Replaced => ($"Replaced{place}", Tone.Success),
            ReplaceOutcome.Pasted => ($"Pasted{place}. Have a look there: the app does not say what it did with it.", Tone.Warning),
            ReplaceOutcome.Changed => ($"Another text is selected{place} now, so nothing was replaced. You can copy the answer.", Tone.Warning),
            ReplaceOutcome.Refused => ($"Legato cannot change the text{place}, so nothing was replaced. You can copy the answer.", Tone.Warning),
            ReplaceOutcome.ClipboardNotSaved =>
                ($"Nothing was replaced. {ClipboardWords} Copy something else and try again. You can also copy the answer.", Tone.Warning),
            _ => ("Nothing was replaced.", Tone.Warning)
        };
    }
}
