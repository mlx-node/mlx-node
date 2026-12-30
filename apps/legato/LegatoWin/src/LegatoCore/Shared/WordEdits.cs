using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class WordEdits
{
    /// <summary>The words of <paramref name="text"/>, one on each line, that <paramref name="known"/> does not have.</summary>
    public static List<string> NewWords(string text, IEnumerable<string> known)
    {
        var seen = new HashSet<string>(known, StringComparer.Ordinal);
        var result = new List<string>();
        foreach (var line in text.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries))
        {
            var trimmed = line.Trim();
            if (trimmed.Length is > 0 and <= 60 && seen.Add(trimmed))
                result.Add(trimmed);
        }
        return result;
    }

    /// <summary>Null when one of the two is empty or both are the same.</summary>
    public static List<WordReplacement>? Adding(string from, string to, IEnumerable<WordReplacement> rows)
    {
        var f = from.Trim();
        var t = to.Trim();
        if (f.Length == 0 || t.Length == 0 || f == t) return null;
        var list = new List<WordReplacement> { WordReplacement.Create(f, t) };
        foreach (var row in rows)
        {
            if (!row.From.Equals(f, StringComparison.OrdinalIgnoreCase))
                list.Add(row);
        }
        return list;
    }
}
