using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class CorrectionWords
{
    public static Tone ToneOf(this CorrectionKind kind) => kind switch
    {
        CorrectionKind.Mistake or CorrectionKind.Spelling => Tone.Danger,
        CorrectionKind.Clarity => Tone.Info,
        CorrectionKind.OwnWord => Tone.Violet,
        _ => Tone.Neutral
    };

    public static string DisplayName(this CorrectionKind kind) => kind switch
    {
        CorrectionKind.Mistake => "Mistake",
        CorrectionKind.Spelling => "Spelling",
        CorrectionKind.Clarity => "Clearer wording",
        CorrectionKind.OwnWord => "Your own word",
        _ => kind.ToString()
    };

    /// <summary>The changed words that can be names: each one can go to the words that nothing changes.</summary>
    public static List<string> KeptWords(this Correction correction)
    {
        if (correction.Kind == CorrectionKind.OwnWord) return [];
        var words = new List<string>();
        foreach (var edit in correction.Edits)
        {
            var word = TrimPunctuationAndWhitespace(edit.Original);
            var newParts = SplitReplacement(edit.Replacement);
            if (word.Length is < 2 or > 40
                || word.Any(char.IsWhiteSpace)
                || !word.Any(char.IsLetter)
                || words.Contains(word, StringComparer.Ordinal)
                || newParts.Contains(word, StringComparer.Ordinal))
            {
                continue;
            }
            words.Add(word);
        }
        return words;
    }

    private static string TrimPunctuationAndWhitespace(string input)
    {
        var start = 0;
        var end = input.Length;
        while (start < end && (char.IsWhiteSpace(input[start]) || char.IsPunctuation(input[start]))) start++;
        while (end > start && (char.IsWhiteSpace(input[end - 1]) || char.IsPunctuation(input[end - 1]))) end--;
        return input[start..end];
    }

    private static List<string> SplitReplacement(string text)
    {
        var parts = new List<string>();
        var start = -1;
        for (var i = 0; i < text.Length; i++)
        {
            var c = text[i];
            var isSep = char.IsWhiteSpace(c) || (char.IsPunctuation(c) && c is not ('\'' or '’' or '-'));
            if (isSep)
            {
                if (start >= 0) { parts.Add(text[start..i]); start = -1; }
            }
            else if (start < 0)
            {
                start = i;
            }
        }
        if (start >= 0) parts.Add(text[start..]);
        return parts;
    }
}
