using System.Text;

namespace LegatoDesk;

/// <summary>
/// Joins wrapped OCR lines that belong to the same paragraph and de-hyphenates broken words.
/// 1:1 port of <c>LegatoDesk/Screen/Paragraphs.swift</c>.
/// </summary>
public static class Paragraphs
{
    /// <summary>Shorter lines are more often a title, button, or menu item than wrapped prose.</summary>
    private const int Shortest = 25;
    private const int ShortestEastAsian = 12;

    private enum GlueKind
    {
        Space,
        Nothing,
        Hyphen
    }

    /// <summary>
    /// Joins wrapped lines in <paramref name="text"/>. <paramref name="isWord"/> reports whether a word
    /// is known to the dictionary of the text's language (used to distinguish compounds like "long-term"
    /// from hyphenated line breaks like "infor-mation").
    /// </summary>
    public static string Join(string text, Func<string, bool> isWord)
    {
        if (string.IsNullOrEmpty(text)) return "";

        var lines = text
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace('\r', '\n')
            .Split('\n')
            .Where(l => l.Any(c => !char.IsWhiteSpace(c)))
            .ToList();

        if (lines.Count == 0) return "";
        if (lines.Any(IsCode)) return string.Join('\n', lines);

        var parts = new List<string>(lines.Count);
        var before = "";

        foreach (var rawLine in lines)
        {
            var line = rawLine.Trim(' ', '\t');
            if (parts.Count > 0 && GetGlue(before, line, isWord) is { } glue)
            {
                var prev = parts[^1];
                var head = glue == GlueKind.Hyphen ? prev[..^1] : prev;
                parts[^1] = head + (glue == GlueKind.Space ? " " : "") + line;
            }
            else
            {
                parts.Add(line);
            }
            before = line;
        }

        return string.Join('\n', parts);
    }

    /// <summary>Code, commands, or URLs: each line stands for itself.</summary>
    private static bool IsCode(string line)
    {
        foreach (var c in line)
        {
            if ("{}<>=|\\_`".Contains(c)) return true;
        }
        if (line.Length > 0 && line[^1] == ';') return true;
        if (line.Contains("://", StringComparison.Ordinal)
            || line.Contains("--", StringComparison.Ordinal)
            || line.Contains("()", StringComparison.Ordinal))
            return true;

        // "example.com" and "coats.first", but not "e.g." or a sentence missing its space.
        for (var i = 2; i < line.Length - 1; i++)
        {
            if (line[i] == '.'
                && char.IsAsciiLetter(line[i - 2])
                && char.IsAsciiLetter(line[i - 1])
                && char.IsAsciiLetterLower(line[i + 1]))
            {
                return true;
            }
        }
        return false;
    }

    private static GlueKind? GetGlue(string line, string next, Func<string, bool> isWord)
    {
        if (line.Length == 0 || next.Length == 0 || IsItem(next)) return null;

        var lastRune = LastRune(line);
        var firstRune = FirstRune(next);

        if (HasNoSpaces(lastRune) || HasNoSpaces(firstRune))
        {
            // These signs never stand at the start of a line, so the line before continues.
            if (",、，。．）」』】》ー々っゃゅょッャュョ".Contains(next[0]))
                return GlueKind.Nothing;

            if (!IsOpen(line) || !IsFull(line, next, ShortestEastAsian))
                return null;

            return (HasNoSpaces(lastRune) && HasNoSpaces(firstRune))
                || !(Rune.IsLetter(lastRune) && Rune.IsLetter(firstRune))
                ? GlueKind.Nothing
                : GlueKind.Space;
        }

        if (!IsOpen(line)) return null;

        if (line[^1] == '-'
            && line.Length >= 2
            && char.IsLetter(line[^2])
            && char.IsLower(next[0]))
        {
            // "long-" + "term" -> compound ("long-term"), "infor-" + "mation" -> one word ("information").
            var head = ExtractTrailingLetters(line[..^1]);
            var tail = ExtractLeadingLetters(next);
            return isWord(head) && isWord(tail) ? GlueKind.Nothing : GlueKind.Hyphen;
        }

        // Hangul has no capitals, and one sign is a syllable.
        if (IsHangul(firstRune) && IsHangul(lastRune))
            return IsFull(line, next, ShortestEastAsian) ? GlueKind.Space : null;

        if (!IsFull(line, next, Shortest)) return null;
        if (char.IsLower(next[0]) || line[^1] == ',') return GlueKind.Space;

        // A short final line starting with a capital (e.g., German noun).
        return RuneCount(next) <= Shortest && IsEnded(next) ? GlueKind.Space : null;
    }

    private static bool IsOpen(string line) =>
        !IsEnded(line) && line[^1] != ':' && line[^1] != '：';

    private static bool IsEnded(string line)
    {
        const string closing = "\"'”’»)]）」』】";
        for (var i = line.Length - 1; i >= 0; i--)
        {
            var c = line[i];
            if (closing.Contains(c)) continue;
            return ".!?。！？…؟।".Contains(c);
        }
        return false;
    }

    private static bool IsFull(string line, string next, int atLeast)
    {
        var lineLen = RuneCount(line);
        var nextLen = RuneCount(next);
        return lineLen >= atLeast && lineLen >= 0.6 * nextLen;
    }

    /// <summary>"• Tickets", "- Tickets", "2. Tickets", "(3) Tickets", "4、Tickets"</summary>
    private static bool IsItem(string line)
    {
        if (line.Length == 0) return false;
        if ("•◦▪‣●○■□·*–—-・※→".Contains(line[0])) return true;

        var i = 0;
        while (i < line.Length && (line[i] == '(' || line[i] == '（')) i++;
        var numStart = i;
        while (i < line.Length && char.IsDigit(line[i])) i++;
        var numLen = i - numStart;
        if (numLen == 0 || numLen > 3 || i >= line.Length) return false;
        return ".)）、．".Contains(line[i]);
    }

    private static bool HasNoSpaces(Rune rune)
    {
        var v = rune.Value;
        return v is (>= 0x2E80 and <= 0x30FF)
            or (>= 0x31F0 and <= 0x31FF)
            or (>= 0x3400 and <= 0x4DBF)
            or (>= 0x4E00 and <= 0x9FFF)
            or (>= 0xF900 and <= 0xFAFF)
            or (>= 0xFF01 and <= 0xFF9F)
            or (>= 0x20000 and <= 0x3FFFF);
    }

    private static bool IsHangul(Rune rune)
    {
        var v = rune.Value;
        return v is (>= 0xAC00 and <= 0xD7AF)
            or (>= 0x1100 and <= 0x11FF)
            or (>= 0x3130 and <= 0x318F);
    }

    private static string ExtractTrailingLetters(string s)
    {
        var i = s.Length;
        while (i > 0 && char.IsLetter(s[i - 1])) i--;
        return s[i..];
    }

    private static string ExtractLeadingLetters(string s)
    {
        var i = 0;
        while (i < s.Length && char.IsLetter(s[i])) i++;
        return s[..i];
    }

    private static Rune FirstRune(string s)
    {
        foreach (var r in s.EnumerateRunes()) return r;
        return default;
    }

    private static Rune LastRune(string s)
    {
        Rune last = default;
        foreach (var r in s.EnumerateRunes()) last = r;
        return last;
    }

    private static int RuneCount(string s)
    {
        var count = 0;
        foreach (var _ in s.EnumerateRunes()) count++;
        return count;
    }
}
