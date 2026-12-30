using LegatoCore.Model;
using LegatoCore.Text;

namespace LegatoCore.Check;

/// <summary>Decides what of a model's answer is a correction. A wrong fix costs more trust than a mistake that nobody showed.</summary>
public sealed class Guards
{
    public IReadOnlyList<string> Keep { get; }
    /// <summary>The person's own rules can ask for other numbers, such as "three" for 3.</summary>
    public bool HasOwnRules { get; }

    public Guards(IReadOnlyList<string>? keep = null, bool hasOwnRules = false)
    {
        Keep = keep ?? [];
        HasOwnRules = hasOwnRules;
    }

    /// <summary>The corrected sentence, or null when nothing of the answer is a correction.</summary>
    public string? Corrected(Sentence sentence, string answer, CorrectionKind kind)
    {
        var old = sentence.Text;
        var @new = answer.Trim();
        if (@new.Any(c => c is '\n' or '\r' or '\u0085' or '\u2028' or '\u2029')) return null;

        if (!string.IsNullOrEmpty(sentence.Mark) && string.IsNullOrEmpty(Sentence.ListMark(old)))
        {
            var newMark = Sentence.ListMark(@new);
            if (newMark.Length > 0) @new = @new[newMark.Length..];
        }

        @new = WithSigns(old, Unquoted(@new, old));
        if (sentence.IsOpen) @new = WithoutEnd(@new, old);

        var kept = Fixed.Places(Keep.Concat(Fixed.Parts(old)), old);
        var moves = new Moves(old, @new);
        var isCut = false;

        @new = WordDiff.Accepted(old, @new, step =>
        {
            if (kept.Any(k => k.Intersects(step.Range) || IsInside(step.Range, k)))
                return true;

            // The person still types here.
            if (sentence.IsOpen && step.IsAtEnd && step.Removed.All(char.IsWhiteSpace) && !moves.Brings(step.Added))
            {
                if (WordDiff.IsWord(step.Added)) isCut = true;
                return true;
            }
            return WordDiff.Plain(step.Removed) == WordDiff.Plain(step.Added);
        });

        if (isCut && moves.LosesWords) return null;
        if (@new == old || string.IsNullOrEmpty(@new) || !KeepsNumbers(old, @new) || !KeepsScripts(old, @new))
            return null;

        var links = Fixed.Parts(old);
        if (!links.All(l => @new.Contains(l, StringComparison.Ordinal))) return null;

        var likeness = WordDiff.Likeness(old, @new);
        if (kind == CorrectionKind.Mistake && likeness < 0.4) return null;

        if (likeness < 0.75 && WordDiff.SharedLetters(old, @new) < 0.87 && IsTranslated(old, @new))
            return null;

        return @new;
    }

    private sealed class Moves
    {
        private readonly HashSet<string> _removed = new(StringComparer.Ordinal);
        public bool LosesWords { get; }

        public Moves(string oldText, string newText)
        {
            var all = Words(newText);
            var loses = false;
            _ = WordDiff.Accepted(oldText, newText, step =>
            {
                var gone = Words(step.Removed);
                _removed.UnionWith(gone);
                if (!WordDiff.IsWord(step.Added) && !gone.IsSubsetOf(all))
                    loses = true;
                return false;
            });
            LosesWords = loses;
        }

        public bool Brings(string added) => Words(added).Overlaps(_removed);

        private static HashSet<string> Words(string text) =>
            new(WordDiff.Tokens(text.ToLowerInvariant()).Where(WordDiff.IsWord), StringComparer.Ordinal);
    }

    private static string WithoutEnd(string @new, string old)
    {
        var endIdx = @new.Length;
        while (endIdx > 0 && Script.IsEndOfSentence(@new[endIdx - 1])) endIdx--;
        var result = @new[..endIdx];
        var end = @new[endIdx..];

        foreach (var (first, last) in new[] { ("¿", "?"), ("¡", "!") })
        {
            if (end.Contains(last, StringComparison.Ordinal) && !old.Contains(first, StringComparison.Ordinal))
            {
                var idx = result.LastIndexOf(first, StringComparison.Ordinal);
                if (idx >= 0) result = result.Remove(idx, first.Length);
            }
        }
        return result;
    }

    private static bool IsTranslated(string oldText, string newText)
    {
        var before = Languages.Detect(oldText, []);
        var after = Languages.Detect(newText, []);
        if (before is null || after is null) return false;
        return !Languages.IsSame(before, after);
    }

    private static bool IsInside(TextRange point, TextRange range) =>
        point.Length == 0 && point.Location > range.Location && point.Location < range.End;

    private bool KeepsNumbers(string oldText, string newText)
    {
        var before = Fixed.Digits(oldText);
        var after = Fixed.Digits(newText);
        if (before.SequenceEqual(after)) return true;
        if (!HasOwnRules) return false;
        var pos = 0;
        foreach (var digit in after)
        {
            var found = before.IndexOf(digit, pos);
            if (found < 0) return false;
            pos = found + 1;
        }
        return true;
    }

    private static bool KeepsScripts(string oldText, string newText)
    {
        var oldFamilies = Script.Families(oldText);
        var newFamilies = Script.Families(newText);
        if (!newFamilies.IsSubsetOf(oldFamilies)) return false;

        var isKept = true;
        _ = WordDiff.Accepted(oldText, newText, step =>
        {
            var removed = Script.Families(step.Removed);
            var added = Script.Families(step.Added);
            if (removed.Count > 0 && added.Count > 0 && !removed.Overlaps(added))
                isKept = false;
            return false;
        });
        return isKept;
    }

    private static string Unquoted(string @new, string old)
    {
        if (@new.Length <= 2) return @new;
        var first = @new[0];
        var last = @new[^1];
        var matches = (first, last) is ('"', '"') or ('“', '”') or ('`', '`') or ('「', '」');
        if (!matches || (old.Length > 0 && old[0] == first)) return @new;
        return @new[1..^1];
    }

    private static string WithSigns(string oldText, string newText)
    {
        var result = newText;
        foreach (var (one, other) in new[] { ("’", "'"), ("…", "...") })
        {
            if (oldText.Contains(one, StringComparison.Ordinal) && !oldText.Contains(other, StringComparison.Ordinal))
                result = result.Replace(other, one, StringComparison.Ordinal);
            else if (!oldText.Contains(one, StringComparison.Ordinal))
                result = result.Replace(one, other, StringComparison.Ordinal);
        }
        return result;
    }
}
