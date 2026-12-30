using LegatoCore.Model;
using LegatoCore.Text;

namespace LegatoCore.Shared;

/// <summary>What the panel does with a text: an action of the person, or the check.</summary>
public sealed record ActionChoice
{
    public const string CheckId = "check";

    public bool IsCheck { get; }
    public WritingAction? Action { get; }

    private ActionChoice(bool isCheck, WritingAction? action)
    {
        IsCheck = isCheck;
        Action = action;
    }

    public static ActionChoice Check { get; } = new(true, null);
    public static ActionChoice ForAction(WritingAction action) => new(false, action);

    public string Id => IsCheck ? CheckId : Action!.Id;
    public string Name => IsCheck ? "Check" : Action!.ShownName;
    public string Symbol => IsCheck ? "text.magnifyingglass" : Action!.Symbol;
    public Tone Tone => IsCheck ? Tone.Success : Action!.Tone;
    public bool IsTranslation => !IsCheck && Action!.Builtin == ActionBuiltin.Translate;
    public bool TakesLanguage => IsTranslation && Action!.Instruction.Contains(WritingAction.LanguageMark, StringComparison.Ordinal);
    public bool IsReplacement => IsCheck || Action!.Result == ActionResult.Replace;

    /// <summary>Every choice, in the order of hotkeys 1..9: pill actions, Check, and the others.</summary>
    public static List<ActionChoice> All(WritingSettings settings)
    {
        var list = new List<ActionChoice>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var choice in InPill(settings).Append(Check).Concat(settings.Actions.Where(a => a.IsOffered).Select(ForAction)))
        {
            if (seen.Add(choice.Id)) list.Add(choice);
        }
        return list;
    }

    private static List<ActionChoice> InPill(WritingSettings settings)
    {
        var list = new List<ActionChoice>();
        foreach (var id in settings.Desk.PillActions.Take(3))
        {
            if (id == CheckId)
            {
                list.Add(Check);
            }
            else if (settings.Actions.FirstOrDefault(a => a.Id == id && a.IsOffered) is { } action)
            {
                list.Add(ForAction(action));
            }
        }
        return list;
    }

    /// <summary>
    /// The places of the pill for <paramref name="text"/>. One word or a short name has a definition, so Define
    /// stands in the place of Explain.
    /// </summary>
    public static List<ActionChoice> Pill(WritingSettings settings, string text)
    {
        var places = InPill(settings);
        var define = settings.Actions.FirstOrDefault(a => a.Builtin == ActionBuiltin.Define && a.IsOffered);
        if (define is null || places.Any(p => p.Id == define.Id) || !ShortText.IsTerm(text))
            return places;

        var explainId = ActionBuiltin.Explain.ToRawValue();
        return places.Select(p => p.Id == explainId ? ForAction(define) : p).ToList();
    }
}

public static class ShortText
{
    private const string DisallowedPunct = ".,;:!?…。、，！？；：";

    /// <summary>One word, or a short name such as "Kestrel Lane".</summary>
    public static bool IsTerm(string text)
    {
        var trimmed = text.Trim();
        if (trimmed.Length is 0 or > 40 || !trimmed.Any(char.IsLetter)) return false;
        if (trimmed.Any(c => c is '\n' or '\r' || DisallowedPunct.Contains(c))) return false;

        var words = trimmed.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        if (words.Length > 1)
            return words.Length <= 3 && words.All(w => w.Length > 0 && char.IsUpper(w[0]));

        // Chinese, Japanese and Thai have no spaces, so a whole sentence looks like one word there.
        if (trimmed.EnumerateRunes().Any(Script.HasNoSpaces))
        {
            var runeCount = trimmed.EnumerateRunes().Count();
            return runeCount <= 5;
        }

        var tokenCount = WordDiff.Tokens(trimmed).Count(WordDiff.IsWord);
        return tokenCount <= 1
            || (tokenCount == 2 && trimmed.Length <= 5)
            || trimmed.Contains('-')
            || trimmed.Contains('\'')
            || trimmed.Contains('’');
    }
}
