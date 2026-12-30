using System.Text;

namespace LegatoCore.Text;

/// <summary>What the pipeline must know about one character/scalar.</summary>
public static class Script
{
    /// <summary>Chinese characters and kana.</summary>
    public static bool IsEastAsian(Rune rune)
    {
        var v = (uint)rune.Value;
        return v is (>= 0x2E80 and <= 0x2FDF)
            or (>= 0x3005 and <= 0x3007)
            or (>= 0x3040 and <= 0x30FF)
            or (>= 0x31F0 and <= 0x31FF)
            or (>= 0x3400 and <= 0x4DBF)
            or (>= 0x4E00 and <= 0x9FFF)
            or (>= 0xF900 and <= 0xFAFF)
            or (>= 0xFF66 and <= 0xFF9F)
            or (>= 0x20000 and <= 0x3FFFF);
    }

    public static bool IsEastAsian(char c) => IsEastAsian(new Rune(c));

    public static bool IsKana(Rune rune)
    {
        var v = (uint)rune.Value;
        return v is (>= 0x3040 and <= 0x30FF) or (>= 0xFF66 and <= 0xFF9F);
    }

    public static bool IsKana(char c) => IsKana(new Rune(c));

    /// <summary>Thai, Lao, Khmer, Burmese: words without spaces between them.</summary>
    private static bool IsUnspaced(uint value) =>
        value is (>= 0x0E00 and <= 0x0EFF)
            or (>= 0x1000 and <= 0x109F)
            or (>= 0x1780 and <= 0x17FF);

    /// <summary>A script that has no spaces between its words, so a change is best shown by character.</summary>
    public static bool HasNoSpaces(Rune rune) =>
        IsEastAsian(rune) || IsUnspaced((uint)rune.Value);

    public static bool HasNoSpaces(char c) => HasNoSpaces(new Rune(c));

    /// <summary>A name for the script of a letter, or null for a digit, a sign or a space.</summary>
    public static string? Family(Rune rune)
    {
        if (!Rune.IsLetter(rune)) return null;
        if (IsEastAsian(rune)) return "han";
        var v = (uint)rune.Value;
        return v switch
        {
            <= 0x02AF or (>= 0x1E00 and <= 0x1EFF) => "latin",
            (>= 0x0370 and <= 0x03FF) or (>= 0x1F00 and <= 0x1FFF) => "greek",
            >= 0x0400 and <= 0x052F => "cyrillic",
            >= 0x0590 and <= 0x05FF => "hebrew",
            (>= 0x0600 and <= 0x06FF) or (>= 0x0750 and <= 0x077F) => "arabic",
            >= 0x0900 and <= 0x0DFF => "indic",
            (>= 0x1100 and <= 0x11FF) or (>= 0x3130 and <= 0x318F) or (>= 0xAC00 and <= 0xD7AF) => "hangul",
            _ => IsUnspaced(v) ? "southeast" : "other"
        };
    }

    public static string? Family(char c) =>
        char.IsSurrogate(c) ? null : Family(new Rune(c));

    public static HashSet<string> Families(string text)
    {
        var set = new HashSet<string>(StringComparer.Ordinal);
        foreach (var rune in text.EnumerateRunes())
        {
            if (Family(rune) is { } family) set.Add(family);
        }
        return set;
    }

    public static bool IsEndOfSentence(Rune rune) =>
        rune.Value is '.' or '!' or '?' or '。' or '！' or '？' or '…' or '؟' or '।';

    public static bool IsEndOfSentence(char c) =>
        c is '.' or '!' or '?' or '。' or '！' or '？' or '…' or '؟' or '।';

    public static bool IsClosing(Rune rune) =>
        rune.Value is '"' or '\'' or '”' or '’' or '»' or ')' or ']' or '）' or '」' or '』' or '】' or '›';

    public static bool IsClosing(char c) =>
        c is '"' or '\'' or '”' or '’' or '»' or ')' or ']' or '）' or '」' or '』' or '】' or '›';
}
