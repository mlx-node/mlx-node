using LegatoCore.Model;

namespace LegatoCore.Text;

/// <summary>One sentence of a text.</summary>
public sealed record Sentence(
    TextRange Range,
    string Text,
    string Mark = "",
    bool StartsLine = false,
    bool IsLast = false)
{
    /// <summary>Ends without a period or another closing sign: the person can still be typing it, or it is an item of a list.</summary>
    public bool IsOpen
    {
        get
        {
            for (var i = Text.Length - 1; i >= 0; i--)
            {
                var c = Text[i];
                if (Script.IsClosing(c)) continue;
                return !Script.IsEndOfSentence(c);
            }
            return true;
        }
    }

    private static readonly HashSet<char> Opening = ['“', '‘', '「', '『', '（', '《', '【', '〈'];

    private static readonly HashSet<string> Bullets =
    [
        "-", "*", "•", "–", "—", "+", "◦", "‣", "·", "☐", "☑"
    ];

    private static readonly HashSet<string> ShortForms = new(StringComparer.Ordinal)
    {
        "st", "sen", "gov", "gen", "rep", "sr", "jr", "sra", "srta", "dra", "mme", "mlle", "hr", "fr", "ft", "inc", "ltd",
        "co", "corp", "hon", "ave", "blvd", "approx", "bzw", "mr", "mrs", "ms", "dr", "prof", "vs", "etc", "eg", "ie",
        "a.m", "p.m", "e.g", "i.e", "u.s", "u.k", "ph.d"
    };

    /// <summary>Short forms only before a number: "I said no."</summary>
    private static readonly HashSet<string> NumberForms = new(StringComparer.Ordinal)
    {
        "no", "fig", "vol", "art", "tel", "oct", "ca"
    };

    public static List<Sentence> Split(string text)
    {
        var sentences = new List<Sentence>();
        var idx = 0;
        while (idx < text.Length)
        {
            // Skip newline characters (CR, LF, CRLF, U+0085, U+2028, U+2029)
            while (idx < text.Length && IsNewline(text[idx])) idx++;
            if (idx >= text.Length) break;

            var lineStart = idx;
            while (idx < text.Length && !IsNewline(text[idx])) idx++;
            var lineEnd = idx;
            var line = text.AsSpan(lineStart, lineEnd - lineStart);

            var markLen = ListMarkLength(line);
            var mark = line[..markLen].ToString();
            var contentSpan = line[markLen..];
            if (!HasNonWhitespace(contentSpan)) continue;

            var content = contentSpan.ToString();
            var contentBase = lineStart + markLen;
            var rawPieces = TokenizeSentences(content);

            var pieces = new List<(int Start, int End)>();
            foreach (var raw in rawPieces)
            {
                var (start, end) = raw;
                while (pieces.Count > 0)
                {
                    var last = pieces[^1];
                    if (last.End == start && last.End > last.Start && Opening.Contains(content[last.End - 1]))
                    {
                        start = last.End - 1;
                        pieces.RemoveAt(pieces.Count - 1);
                        if (last.Start < start) pieces.Add((last.Start, start));
                    }
                    else
                    {
                        break;
                    }
                }

                if (pieces.Count > 0)
                {
                    var last = pieces[^1];
                    var prevSlice = content.AsSpan(last.Start, last.End - last.Start);
                    var nextSlice = content.AsSpan(start, end - start);
                    if (IsOne(prevSlice, nextSlice, start, content))
                    {
                        pieces[^1] = (last.Start, end);
                        continue;
                    }
                }
                pieces.Add((start, end));
            }

            if (pieces.Count == 0) pieces.Add((0, content.Length));

            var isFirst = true;
            foreach (var (pStart, pEnd) in pieces)
            {
                var trimmed = TrimSpan(content, pStart, pEnd);
                if (trimmed is null) continue;
                var (tStart, tEnd) = trimmed.Value;
                var range = new TextRange(contentBase + tStart, tEnd - tStart);
                sentences.Add(new Sentence(
                    Range: range,
                    Text: content[tStart..tEnd],
                    Mark: isFirst ? mark : "",
                    StartsLine: isFirst,
                    IsLast: false));
                isFirst = false;
            }
        }

        if (sentences.Count > 0)
            sentences[^1] = sentences[^1] with { IsLast = true };

        return sentences;
    }

    /// <summary>Returns the prefix list mark of a line (e.g. "- ", "* ", "• ", "3. ", "b) ", and leading space).</summary>
    public static string ListMark(string line) => line[..ListMarkLength(line.AsSpan())];

    private static int ListMarkLength(ReadOnlySpan<char> line)
    {
        var i = 0;
        while (i < line.Length && char.IsWhiteSpace(line[i])) i++;
        var wordStart = i;
        while (i < line.Length && !char.IsWhiteSpace(line[i])) i++;
        var wordEnd = i;
        if (wordEnd == wordStart || i >= line.Length || !char.IsWhiteSpace(line[i]))
            return 0;

        var word = line[wordStart..wordEnd];
        var isBullet = Bullets.Contains(word.ToString());
        var isNumber = word.Length is > 1 and <= 4
            && (word[^1] == '.' || word[^1] == ')')
            && (AllDigits(word[..^1]) || (word.Length == 2 && word[1] == ')' && char.IsLetter(word[0])));

        if (!isBullet && !isNumber) return 0;

        while (i < line.Length && char.IsWhiteSpace(line[i])) i++;
        return i;
    }

    /// <summary>Splits a single line into candidate sentence ranges matching NLTokenizer(unit: .sentence).</summary>
    private static List<(int Start, int End)> TokenizeSentences(string text)
    {
        var result = new List<(int Start, int End)>();
        var start = 0;
        var i = 0;
        while (i < text.Length)
        {
            var c = text[i];
            if (Script.IsEndOfSentence(c))
            {
                // Consume consecutive sentence-ending marks (e.g., "...", "?!", "！！")
                var j = i + 1;
                while (j < text.Length && Script.IsEndOfSentence(text[j])) j++;
                var isEllipsis = c == '…' || (c == '.' && j - i >= 2);
                // Consume closing quotes/brackets immediately following (including German closing “ when „ appeared earlier)
                while (j < text.Length && (Script.IsClosing(text[j]) || (text[j] == '“' && text.AsSpan(start, i - start).Contains('„')))) j++;

                // Mid-sentence ellipsis before a lowercase continuation does not end the sentence.
                if (isEllipsis && j < text.Length)
                {
                    var probe = j;
                    while (probe < text.Length && char.IsWhiteSpace(text[probe])) probe++;
                    if (probe < text.Length && char.IsLower(text[probe]))
                    {
                        i = j;
                        continue;
                    }
                }

                var isEastBoundary = c is '。' or '！' or '？' or '…' or '।';
                if (j >= text.Length)
                {
                    result.Add((start, text.Length));
                    start = text.Length;
                    break;
                }

                if (char.IsWhiteSpace(text[j]))
                {
                    var wsEnd = j;
                    while (wsEnd < text.Length && char.IsWhiteSpace(text[wsEnd])) wsEnd++;
                    result.Add((start, wsEnd));
                    start = wsEnd;
                    i = wsEnd;
                    continue;
                }

                if (isEastBoundary)
                {
                    result.Add((start, j));
                    start = j;
                    i = j;
                    continue;
                }
            }
            i++;
        }

        if (start < text.Length)
            result.Add((start, text.Length));
        return result;
    }

    private static bool IsOne(ReadOnlySpan<char> piece, ReadOnlySpan<char> next, int nextStart, string text) =>
        EndsInNumber(piece) || EndsInShortForm(piece, next) || IsInsideWord(nextStart, text) || GoesOn(piece, next);

    private static bool EndsInShortForm(ReadOnlySpan<char> piece, ReadOnlySpan<char> next)
    {
        var last = LastWord(piece);
        if (last.Length < 2 || last[^1] != '.') return false;

        var core = last[..^1];
        var s = 0;
        while (s < core.Length && !char.IsLetter(core[s]) && !char.IsNumber(core[s])) s++;
        var word = core[s..].ToString().ToLowerInvariant();
        if (word.Length == 0) return false;
        if (word.Length == 1) return !word.Any(Script.HasNoSpaces);
        if (ShortForms.Contains(word)) return true;
        if (NumberForms.Contains(word))
        {
            var nextFirst = FirstNonWhitespace(next);
            return nextFirst.HasValue && char.IsNumber(nextFirst.Value);
        }
        return false;
    }

    private static bool GoesOn(ReadOnlySpan<char> piece, ReadOnlySpan<char> next)
    {
        var last = LastNonWhitespace(piece);
        if (last is null || (!Script.IsClosing(last.Value) && last.Value != '“')) return false;
        var first = FirstNonWhitespace(next);
        return first.HasValue && char.IsLower(first.Value);
    }

    private static bool EndsInNumber(ReadOnlySpan<char> piece)
    {
        var last = LastWord(piece);
        return last.Length is >= 2 and <= 3 && last[^1] == '.' && AllDigits(last[..^1]);
    }

    private static bool IsInsideWord(int place, string text)
    {
        if (place <= 0 || place >= text.Length) return false;
        var before = text[place - 1];
        var at = text[place];
        return char.IsAscii(before) && !char.IsWhiteSpace(before) && char.IsAscii(at) && !char.IsWhiteSpace(at);
    }

    private static ReadOnlySpan<char> LastWord(ReadOnlySpan<char> span)
    {
        var end = span.Length;
        while (end > 0 && char.IsWhiteSpace(span[end - 1])) end--;
        var start = end;
        while (start > 0 && !char.IsWhiteSpace(span[start - 1])) start--;
        return span[start..end];
    }

    private static char? FirstNonWhitespace(ReadOnlySpan<char> span)
    {
        foreach (var c in span)
        {
            if (!char.IsWhiteSpace(c)) return c;
        }
        return null;
    }

    private static char? LastNonWhitespace(ReadOnlySpan<char> span)
    {
        for (var i = span.Length - 1; i >= 0; i--)
        {
            if (!char.IsWhiteSpace(span[i])) return span[i];
        }
        return null;
    }

    private static bool AllDigits(ReadOnlySpan<char> span)
    {
        if (span.IsEmpty) return false;
        foreach (var c in span)
        {
            if (!char.IsDigit(c)) return false;
        }
        return true;
    }

    private static bool HasNonWhitespace(ReadOnlySpan<char> span)
    {
        foreach (var c in span)
        {
            if (!char.IsWhiteSpace(c)) return true;
        }
        return false;
    }

    private static (int Start, int End)? TrimSpan(string text, int start, int end)
    {
        while (start < end && char.IsWhiteSpace(text[start])) start++;
        while (end > start && char.IsWhiteSpace(text[end - 1])) end--;
        return start < end ? (start, end) : null;
    }

    private static bool IsNewline(char c) => c is '\n' or '\r' or '\u0085' or '\u2028' or '\u2029';
}
