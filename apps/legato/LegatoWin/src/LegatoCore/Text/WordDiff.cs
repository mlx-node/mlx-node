using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Text;

/// <summary>
/// The words that two versions of a sentence do not share. Words in a script with spaces, characters in Chinese,
/// Japanese and Thai.
/// </summary>
public sealed class WordDiff
{
    private readonly record struct Change(int OldStart, int OldEnd, int NewStart, int NewEnd)
    {
        public bool OldIsEmpty => OldStart == OldEnd;
        public bool NewIsEmpty => NewStart == NewEnd;
    }

    /// <summary>One change with its place in the old text, for a rule that takes it back.</summary>
    public readonly record struct Step(TextRange Range, string Removed, string Added, bool IsAtEnd);

    public IReadOnlyList<DiffPiece> Pieces { get; }

    /// <summary>The ranges are in UTF-16 units of the old text, after offset.</summary>
    public IReadOnlyList<TextEdit> Edits { get; }

    public WordDiff(string oldText, string newText, int offset = 0)
    {
        var before = Tokens(oldText);
        var after = Tokens(newText);
        var changes = ComputeChanges(before, after);
        Pieces = BuildPieces(changes, before, after);

        var starts = new int[before.Count + 1];
        starts[0] = offset;
        for (var i = 0; i < before.Count; i++)
            starts[i + 1] = starts[i] + before[i].Length;

        var edits = new List<TextEdit>();
        foreach (var change in Readable(changes, before, after))
        {
            var original = JoinRange(before, change.OldStart, change.OldEnd);
            var replacement = JoinRange(after, change.NewStart, change.NewEnd);
            if (original == replacement) continue;
            edits.Add(new TextEdit(
                new TextRange(starts[change.OldStart], original.Length),
                original,
                replacement));
        }
        Edits = edits;
    }

    /// <summary><paramref name="newText"/> without the changes that <paramref name="refuses"/> names.</summary>
    public static string Accepted(string oldText, string newText, Func<Step, bool> refuses)
    {
        var before = Tokens(oldText);
        var after = Tokens(newText);
        var starts = new int[before.Count + 1];
        for (var i = 0; i < before.Count; i++)
            starts[i + 1] = starts[i] + before[i].Length;

        var plainBefore = before.Select(Plain).ToList();
        var plainAfter = after.Select(Plain).ToList();

        var result = new StringBuilder();
        var done = 0;
        foreach (var change in ComputeChanges(plainBefore, plainAfter))
        {
            AppendRange(result, before, done, change.OldStart);
            var place = starts[change.OldStart];
            var step = new Step(
                Range: new TextRange(place, starts[change.OldEnd] - place),
                Removed: JoinRange(before, change.OldStart, change.OldEnd),
                Added: JoinRange(after, change.NewStart, change.NewEnd),
                IsAtEnd: change.OldEnd == before.Count);
            result.Append(refuses(step) ? step.Removed : step.Added);
            done = change.OldEnd;
        }
        AppendRange(result, before, done, before.Count);
        return result.ToString();
    }

    /// <summary>How much of both texts is the same, from 0 to 1.</summary>
    public static double Likeness(string oldText, string newText)
    {
        var words = Share(Tokens(oldText).Where(IsWord).ToList(), Tokens(newText).Where(IsWord).ToList());
        return words >= 0.5 || oldText.Length > 1000
            ? words
            : Math.Max(words, SharedLetters(oldText, newText) - 0.15);
    }

    public static double SharedLetters(string oldText, string newText) =>
        Share(oldText.ToLowerInvariant().ToCharArray(), newText.ToLowerInvariant().ToCharArray());

    private static double Share<T>(IReadOnlyList<T> a, IReadOnlyList<T> b) where T : notnull
    {
        if (a.Count == 0 && b.Count == 0) return 1.0;
        var (removed, _) = DiffIndices(a, b);
        return (2.0 * (a.Count - removed.Count)) / (a.Count + b.Count);
    }

    /// <summary><paramref name="text"/> without what is only a way to draw the same sign.</summary>
    public static string Plain(string text)
    {
        var sb = new StringBuilder(text.Length);
        foreach (var c in text)
        {
            switch (c)
            {
                case '“' or '”' or '„' or '«' or '»': sb.Append('"'); break;
                case '’' or '‘': sb.Append('\''); break;
                case '–' or '—': sb.Append('-'); break;
                case '…': sb.Append("..."); break;
                case '\u00A0' or '\u202F' or '\u3000': sb.Append(' '); break;
                default: sb.Append(c); break;
            }
        }
        return sb.ToString();
    }

    public static List<string> Tokens(string text)
    {
        var tokens = new List<string>();
        var word = new StringBuilder();

        void Close()
        {
            if (word.Length > 0)
            {
                tokens.Add(word.ToString());
                word.Clear();
            }
        }

        // Split into Rune units so surrogate pairs stay intact.
        var runes = text.EnumerateRunes().ToArray();
        for (var i = 0; i < runes.Length; i++)
        {
            var r = runes[i];
            if (IsPartOfWord(r) || Joins(runes, i))
            {
                word.Append(r.ToString());
            }
            else
            {
                Close();
                tokens.Add(r.ToString());
            }
        }
        Close();
        return tokens;
    }

    private static bool IsPartOfWord(Rune rune) =>
        (Rune.IsLetter(rune) || Rune.IsNumber(rune) || rune.Value == '_') && !Script.HasNoSpaces(rune);

    private static bool Joins(Rune[] runes, int index)
    {
        if (index <= 0 || index + 1 >= runes.Length) return false;
        var v = runes[index].Value;
        if (v is not ('\'' or '’' or '-' or '.' or '@' or '/' or ':')) return false;
        return IsPartOfWord(runes[index - 1]) && IsPartOfWord(runes[index + 1]);
    }

    public static bool IsWord(string token) => token.EnumerateRunes().Any(r => Rune.IsLetter(r) || Rune.IsNumber(r));

    private static bool IsSpace(string token) => token.Length > 0 && token.All(char.IsWhiteSpace);

    private static List<Change> ComputeChanges(IReadOnlyList<string> oldTokens, IReadOnlyList<string> newTokens)
    {
        var start = 0;
        while (start < oldTokens.Count && start < newTokens.Count && oldTokens[start] == newTokens[start])
            start++;

        var end = 0;
        while (end < oldTokens.Count - start
            && end < newTokens.Count - start
            && oldTokens[oldTokens.Count - 1 - end] == newTokens[newTokens.Count - 1 - end])
        {
            end++;
        }

        var aLen = oldTokens.Count - start - end;
        var bLen = newTokens.Count - start - end;
        if (aLen == 0 && bLen == 0) return [];

        var a = new string[aLen];
        var b = new string[bLen];
        for (var k = 0; k < aLen; k++) a[k] = oldTokens[start + k];
        for (var k = 0; k < bLen; k++) b[k] = newTokens[start + k];

        var (removed, added) = DiffIndices(a, b);
        var changes = new List<Change>();
        var i = 0;
        var j = 0;
        while (i < aLen || j < bLen)
        {
            var fromI = i;
            var fromJ = j;
            while (removed.Contains(i) || added.Contains(j))
            {
                if (removed.Contains(i)) i++;
                else j++;
            }
            if (i != fromI || j != fromJ)
                changes.Add(new Change(start + fromI, start + i, start + fromJ, start + j));
            if (i < aLen && j < bLen)
            {
                i++;
                j++;
            }
        }

        return Joined(changes, oldTokens).Select(c => Tightened(c, oldTokens, newTokens)).ToList();
    }

    /// <summary>Myers O((N+M)D) shortest edit script returning removed indices in a and added indices in b.</summary>
    private static (HashSet<int> Removed, HashSet<int> Added) DiffIndices<T>(IReadOnlyList<T> a, IReadOnlyList<T> b)
        where T : notnull
    {
        var n = a.Count;
        var m = b.Count;
        var eq = EqualityComparer<T>.Default;
        var removed = new HashSet<int>();
        var added = new HashSet<int>();
        if (n == 0)
        {
            for (var j = 0; j < m; j++) added.Add(j);
            return (removed, added);
        }
        if (m == 0)
        {
            for (var i = 0; i < n; i++) removed.Add(i);
            return (removed, added);
        }

        var max = n + m;
        var offset = max;
        var v = new int[2 * max + 1];
        var trace = new List<int[]>();

        for (var d = 0; d <= max; d++)
        {
            var snapshot = new int[v.Length];
            Array.Copy(v, snapshot, v.Length);
            trace.Add(snapshot);

            for (var k = -d; k <= d; k += 2)
            {
                int x;
                if (k == -d || (k != d && v[offset + k - 1] < v[offset + k + 1]))
                    x = v[offset + k + 1];
                else
                    x = v[offset + k - 1] + 1;

                var y = x - k;
                while (x < n && y < m && eq.Equals(a[x], b[y]))
                {
                    x++;
                    y++;
                }
                v[offset + k] = x;

                if (x >= n && y >= m)
                {
                    // Backtrack through trace
                    var bx = n;
                    var by = m;
                    for (var bd = d; bd > 0; bd--)
                    {
                        var prev = trace[bd];
                        var bk = bx - by;
                        int prevK;
                        if (bk == -bd || (bk != bd && prev[offset + bk - 1] < prev[offset + bk + 1]))
                            prevK = bk + 1;
                        else
                            prevK = bk - 1;

                        var prevX = prev[offset + prevK];
                        var prevY = prevX - prevK;

                        while (bx > prevX && by > prevY)
                        {
                            bx--;
                            by--;
                        }

                        if (bx == prevX)
                            added.Add(by - 1);
                        else
                            removed.Add(bx - 1);

                        bx = prevX;
                        by = prevY;
                    }
                    return (removed, added);
                }
            }
        }

        for (var i = 0; i < n; i++) removed.Add(i);
        for (var j = 0; j < m; j++) added.Add(j);
        return (removed, added);
    }

    private static List<Change> Joined(List<Change> changes, IReadOnlyList<string> oldTokens)
    {
        var result = new List<Change>();
        foreach (var change in changes)
        {
            if (result.Count > 0 && AllSpace(oldTokens, result[^1].OldEnd, change.OldStart))
            {
                var last = result[^1];
                result[^1] = new Change(last.OldStart, change.OldEnd, last.NewStart, change.NewEnd);
            }
            else
            {
                result.Add(change);
            }
        }
        return result;
    }

    private static Change Tightened(Change change, IReadOnlyList<string> oldTokens, IReadOnlyList<string> newTokens)
    {
        while (!change.OldIsEmpty && !change.NewIsEmpty && oldTokens[change.OldStart] == newTokens[change.NewStart])
            change = change with { OldStart = change.OldStart + 1, NewStart = change.NewStart + 1 };
        while (!change.OldIsEmpty && !change.NewIsEmpty && oldTokens[change.OldEnd - 1] == newTokens[change.NewEnd - 1])
            change = change with { OldEnd = change.OldEnd - 1, NewEnd = change.NewEnd - 1 };
        return change;
    }

    private static List<DiffPiece> BuildPieces(
        List<Change> changes,
        IReadOnlyList<string> oldTokens,
        IReadOnlyList<string> newTokens)
    {
        var pieces = new List<DiffPiece>();
        void Add(DiffChange change, IReadOnlyList<string> source, int start, int end)
        {
            if (end > start) pieces.Add(new DiffPiece(change, JoinRange(source, start, end)));
        }

        var done = 0;
        foreach (var change in changes)
        {
            Add(DiffChange.Same, oldTokens, done, change.OldStart);
            Add(DiffChange.Removed, oldTokens, change.OldStart, change.OldEnd);
            Add(DiffChange.Added, newTokens, change.NewStart, change.NewEnd);
            done = change.OldEnd;
        }
        Add(DiffChange.Same, oldTokens, done, oldTokens.Count);
        return pieces;
    }

    private static List<Change> Readable(
        List<Change> changes,
        IReadOnlyList<string> oldTokens,
        IReadOnlyList<string> newTokens)
    {
        var result = new List<Change>();
        for (var index = 0; index < changes.Count; index++)
        {
            var change = changes[index];
            var floor = result.Count > 0 ? result[^1].OldEnd : 0;
            var ceiling = index + 1 < changes.Count ? changes[index + 1].OldStart : oldTokens.Count;
            var sideSource = change.OldIsEmpty ? newTokens : oldTokens;
            var sideStart = change.OldIsEmpty ? change.NewStart : change.OldStart;
            var sideEnd = change.OldIsEmpty ? change.NewEnd : change.OldEnd;

            if (change.OldIsEmpty || change.NewIsEmpty || AllSpace(sideSource, sideStart, sideEnd))
            {
                var before = WordBefore(change.OldStart, floor, oldTokens);
                var after = WordAfter(change.OldEnd, ceiling, oldTokens);
                string? first = null;
                for (var k = sideStart; k < sideEnd; k++)
                {
                    if (!IsSpace(sideSource[k])) { first = sideSource[k]; break; }
                }
                var takesBefore = first is not null && (!IsWord(first) || first.EnumerateRunes().Any(Script.HasNoSpaces));
                if (before.HasValue && (takesBefore || !after.HasValue))
                {
                    var delta = change.OldStart - before.Value;
                    change = change with { NewStart = change.NewStart - delta, OldStart = before.Value };
                }
                else if (after.HasValue)
                {
                    var delta = after.Value - change.OldEnd;
                    change = change with { NewEnd = change.NewEnd + delta, OldEnd = after.Value };
                }
            }

            if (result.Count > 0 && result[^1].OldEnd == change.OldStart)
            {
                var last = result[^1];
                result[^1] = new Change(last.OldStart, change.OldEnd, last.NewStart, change.NewEnd);
            }
            else
            {
                result.Add(change);
            }
        }
        return result;
    }

    private static int? WordBefore(int place, int floor, IReadOnlyList<string> oldTokens)
    {
        var index = place - 1;
        while (index >= floor && IsSpace(oldTokens[index])) index--;
        return index >= floor ? index : null;
    }

    private static int? WordAfter(int place, int ceiling, IReadOnlyList<string> oldTokens)
    {
        var index = place;
        while (index < ceiling && IsSpace(oldTokens[index])) index++;
        return index < ceiling ? index + 1 : null;
    }

    private static bool AllSpace(IReadOnlyList<string> tokens, int start, int end)
    {
        for (var i = start; i < end; i++)
        {
            if (!IsSpace(tokens[i])) return false;
        }
        return true;
    }

    private static string JoinRange(IReadOnlyList<string> tokens, int start, int end)
    {
        if (end <= start) return "";
        if (end - start == 1) return tokens[start];
        var sb = new StringBuilder();
        AppendRange(sb, tokens, start, end);
        return sb.ToString();
    }

    private static void AppendRange(StringBuilder sb, IReadOnlyList<string> tokens, int start, int end)
    {
        for (var i = start; i < end; i++) sb.Append(tokens[i]);
    }
}
