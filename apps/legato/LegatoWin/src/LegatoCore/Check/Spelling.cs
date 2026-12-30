using System.Text;
using LegatoCore.Model;
using LegatoCore.Text;

namespace LegatoCore.Check;

public sealed record WordFix(TextRange Range, string Replacement);

/// <summary>The words of a sentence that the device does not know.</summary>
public interface ISpellChecker
{
    /// <summary><paramref name="language"/> is a BCP 47 tag.</summary>
    IReadOnlyList<WordFix> Fixes(string text, string language, EnglishVariant english);
}

/// <summary>Finds nothing, for tests and non-spellchecked environments.</summary>
public sealed class NoSpellChecker : ISpellChecker
{
    public static NoSpellChecker Instance { get; } = new();

    public IReadOnlyList<WordFix> Fixes(string text, string language, EnglishVariant english) => [];
}

public static class Spelling
{
    /// <summary>Two words that people write as one.</summary>
    private static readonly Dictionary<string, string> TwoWords = new(StringComparer.Ordinal)
    {
        ["alot"] = "a lot",
        ["aswell"] = "as well",
        ["atleast"] = "at least",
        ["infact"] = "in fact",
        ["incase"] = "in case",
        ["eachother"] = "each other",
        ["noone"] = "no one",
        ["everytime"] = "every time",
        ["abit"] = "a bit",
        ["alittle"] = "a little",
        ["thankyou"] = "thank you"
    };

    /// <summary>What the device finds in <paramref name="text"/>: first the compound typos, then those that <paramref name="checker"/> does not know.</summary>
    public static List<WordFix> Fixes(string text, string language, EnglishVariant english, ISpellChecker checker)
    {
        var own = new List<WordFix>();
        if (Languages.IsSame(language, "en"))
        {
            var place = 0;
            foreach (var token in WordDiff.Tokens(text))
            {
                var range = new TextRange(place, token.Length);
                place = range.End;
                if (!TwoWords.TryGetValue(token.ToLowerInvariant(), out var words)) continue;
                var isCapital = token.Length > 0 && char.IsUpper(token[0]);
                var replacement = isCapital ? char.ToUpperInvariant(words[0]) + words[1..] : words;
                own.Add(new WordFix(range, replacement));
            }
        }

        foreach (var fix in checker.Fixes(text, language, english))
        {
            if (!own.Any(o => o.Range.Intersects(fix.Range)))
                own.Add(fix);
        }
        return own;
    }

    /// <summary><paramref name="fixes"/> without the words that a list cannot judge: names, short forms, code, and the word being typed.</summary>
    public static List<WordFix> Filtered(IEnumerable<WordFix> fixes, Sentence sentence, IReadOnlyList<string> keep)
    {
        var text = sentence.Text;
        var kept = Fixed.Places(keep.Concat(Fixed.Parts(text)), text);
        var result = new List<WordFix>();
        foreach (var fix in fixes)
        {
            if (fix.Range.Length <= 0 || !fix.Range.FitsIn(text)) continue;
            var word = fix.Range.SubstringOf(text);
            if (fix.Replacement == word) continue;
            if (word.Length < 3 || word.Any(char.IsDigit) || word.Skip(1).Any(char.IsUpper))
                continue;
            // A capital letter inside a sentence is a name.
            if (char.IsUpper(word[0]) && fix.Range.Location != 0) continue;
            if (sentence.IsLast && sentence.IsOpen && fix.Range.End == text.Length) continue;
            if (kept.Any(k => k.Intersects(fix.Range))) continue;
            result.Add(fix);
        }
        return result;
    }

    public static string Applied(IEnumerable<WordFix> fixes, string text)
    {
        var sb = new StringBuilder(text);
        foreach (var fix in fixes.OrderByDescending(f => f.Range.Location))
        {
            if (fix.Range.Location >= 0 && fix.Range.End <= sb.Length)
            {
                sb.Remove(fix.Range.Location, fix.Range.Length);
                sb.Insert(fix.Range.Location, fix.Replacement);
            }
        }
        return sb.ToString();
    }

    /// <summary>The places in <paramref name="text"/> with something that the person always writes by mistake, and what stands there instead.</summary>
    public static List<WordFix> OwnFixes(this WordList wordList, string text)
    {
        var fixes = new List<WordFix>();
        var fixedPlaces = Fixed.Places(Fixed.Parts(text), text);

        foreach (var replacement in wordList.Replacements)
        {
            var from = replacement.From.Trim();
            if (string.IsNullOrEmpty(from) || from == replacement.To) continue;

            var done = FindCaseInsensitive(replacement.To.Trim(), text);
            var protectedRanges = new List<TextRange>(fixedPlaces.Count + done.Count);
            protectedRanges.AddRange(fixedPlaces);
            protectedRanges.AddRange(done);

            foreach (var range in FindCaseInsensitive(from, text))
            {
                if (!Fixed.IsWhole(range, text) || !Fixed.IsAlone(range, text)) continue;
                if (fixes.Any(f => f.Range.Intersects(range))) continue;
                if (protectedRanges.Any(p => p.Length > range.Length && p.Intersects(range))) continue;

                var matched = range.SubstringOf(text);
                var isCapital = matched.Length > 0 && char.IsUpper(matched[0]) && char.IsLower(from[0]);
                var to = isCapital && replacement.To.Length > 0
                    ? char.ToUpper(replacement.To[0]) + replacement.To[1..]
                    : replacement.To;

                if (matched != to) fixes.Add(new WordFix(range, to));
            }
        }
        return fixes;
    }

    private static List<TextRange> FindCaseInsensitive(string needle, string haystack)
    {
        var result = new List<TextRange>();
        if (string.IsNullOrEmpty(needle)) return result;
        var pos = 0;
        while (pos < haystack.Length)
        {
            var idx = haystack.IndexOf(needle, pos, StringComparison.OrdinalIgnoreCase);
            if (idx < 0) break;
            result.Add(new TextRange(idx, needle.Length));
            pos = idx + needle.Length;
        }
        return result;
    }
}
