using System.Globalization;
using LegatoCore.Model;
using LegatoCore.Text;

namespace LegatoCore.Check;

/// <summary>The parts of a sentence that no check changes.</summary>
public static class Fixed
{
    private const string TrailingPunctuation = ".,;:!?。，；：！？";
    private const string LeadingOpening = "([{<\"'“‘「（";
    private const string JoinBefore = ".&-/@_'’";
    private const string JoinAfter = ".&-/@_";

    /// <summary>Links, addresses, names with @, tags with #, paths, and code between backticks, as they stand in the text.</summary>
    public static List<string> Parts(string text)
    {
        var parts = new List<string>();
        var pieces = text.Split('`');
        for (var index = 0; index < pieces.Length; index++)
        {
            var piece = pieces[index];
            if (index % 2 == 1 && index + 1 < pieces.Length)
            {
                parts.Add($"`{piece}`");
                continue;
            }
            foreach (var word in piece.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
            {
                var start = 0;
                var end = word.Length;
                while (end > start && (TrailingPunctuation.Contains(word[end - 1]) || Script.IsClosing(word[end - 1])))
                    end--;
                while (start < end && LeadingOpening.Contains(word[start]))
                    start++;
                var bare = word.AsSpan(start, end - start);
                if (IsLink(bare)) parts.Add(bare.ToString());
            }
        }
        return parts;
    }

    private static bool IsLink(ReadOnlySpan<char> word)
    {
        if (word.Contains("://", StringComparison.Ordinal) || word.StartsWith("www.", StringComparison.Ordinal))
            return true;
        if (word.StartsWith("@", StringComparison.Ordinal) || word.StartsWith("#", StringComparison.Ordinal))
            return word.Length > 1;
        if (word.Contains('@'))
            return word.Contains('.');
        // example.com/docs and src/main.ts, and not and/or.
        if (!word.Contains('/')) return false;
        foreach (var c in word)
        {
            if (Script.HasNoSpaces(c)) return false;
        }
        return word.Contains('.') || word.StartsWith("/", StringComparison.Ordinal) || word.StartsWith("~", StringComparison.Ordinal);
    }

    /// <summary>The places of <paramref name="words"/> in <paramref name="text"/>, written exactly like that and as whole words. In UTF-16 units.</summary>
    public static List<TextRange> Places(IEnumerable<string> words, string text)
    {
        var places = new List<TextRange>();
        foreach (var word in words)
        {
            if (string.IsNullOrEmpty(word)) continue;
            var pos = 0;
            while (pos < text.Length)
            {
                var found = text.IndexOf(word, pos, StringComparison.Ordinal);
                if (found < 0) break;
                var range = new TextRange(found, word.Length);
                if (IsWhole(range, text)) places.Add(range);
                pos = range.End;
            }
        }
        return places;
    }

    /// <summary>No letter goes on before or after <paramref name="range"/>. In a script without spaces every place is a word.</summary>
    public static bool IsWhole(TextRange range, string text)
    {
        static bool IsOpen(char? inside, char? outside)
        {
            if (inside is null || outside is null) return true;
            var inWord = char.IsLetterOrDigit(inside.Value);
            var outWord = char.IsLetterOrDigit(outside.Value);
            if (!inWord || !outWord) return true;
            return Script.HasNoSpaces(inside.Value) || Script.HasNoSpaces(outside.Value);
        }

        if (range.Length <= 0 || !range.FitsIn(text)) return true;
        char? before = range.Location > 0 ? text[range.Location - 1] : null;
        char? after = range.End < text.Length ? text[range.End] : null;
        return IsOpen(text[range.Location], before) && IsOpen(text[range.End - 1], after);
    }

    /// <summary>Not a part of U.S., R&amp;D, u-turn or don't. In u've, the u is a word.</summary>
    public static bool IsAlone(TextRange range, string text)
    {
        static bool IsLetterOrNum(char? c) => c.HasValue && char.IsLetterOrDigit(c.Value);

        if (range.Location >= 2)
        {
            var sign = text[range.Location - 1];
            var prev = text[range.Location - 2];
            if (JoinBefore.Contains(sign) && IsLetterOrNum(prev)) return false;
        }
        if (range.End + 2 <= text.Length)
        {
            var sign = text[range.End];
            var next = text[range.End + 1];
            if (JoinAfter.Contains(sign) && IsLetterOrNum(next)) return false;
        }
        return true;
    }

    public static List<int> Digits(string text)
    {
        var result = new List<int>();
        foreach (var rune in text.EnumerateRunes())
        {
            if (Script.IsEastAsian(rune)) continue;
            var num = CharUnicodeInfo.GetDecimalDigitValue(rune.ToString(), 0);
            if (num >= 0) result.Add(num);
        }
        return result;
    }
}
