using LegatoCore.Prompts;

namespace LegatoCore.Rewrite;

/// <summary>
/// Takes away what a model puts around its answer: blank lines, tags such as &lt;text&gt;, a code fence, quotes.
/// It works on the answer so far and shows nothing that can still turn out to be such a mark.
/// </summary>
public sealed class AnswerCleaner
{
    private const string Fence = "```";
    private const int LongestTag = 24;

    private static readonly HashSet<string> Wrappers = new(StringComparer.Ordinal)
    {
        "answer", "output", "reply", "response", "result", "rewrite", "rewritten", "text", "translation"
    };

    private static readonly Dictionary<char, char> Quotes = new()
    {
        ['"'] = '"',
        ['“'] = '”',
        ['„'] = '“',
        ['«'] = '»',
        ['「'] = '」',
        ['『'] = '』'
    };

    private readonly string _source;
    private readonly bool _hasFence;
    private readonly bool _keepsQuotes;

    public AnswerCleaner(string source, bool keepsQuotes = false)
    {
        _keepsQuotes = keepsQuotes;
        _source = source.Trim();
        _hasFence = _source.StartsWith(Fence, StringComparison.Ordinal);
    }

    /// <summary><paramref name="raw"/> is the whole answer so far.</summary>
    public string Clean(string raw, bool isOver)
    {
        var text = raw.TrimStart();
        var closing = new List<string>();
        var (tagKind, tagName) = ReadTag(text);
        switch (tagKind)
        {
            case TagKind.None:
                closing.Add($"</{PromptText.Tag}>");
                break;
            case TagKind.Half:
                if (!isOver) return "";
                break;
            case TagKind.Whole:
                text = text[(tagName!.Length + 2)..].TrimStart();
                closing.Add($"</{tagName}>");
                break;
        }

        if (!_hasFence)
        {
            if (!isOver && Fence.StartsWith(text, StringComparison.Ordinal) && text.Length > 0) return "";
            if (text.StartsWith(Fence, StringComparison.Ordinal) && IsOneBlock(text))
            {
                var nl = text.IndexOfAny(['\n', '\r']);
                if (nl < 0) return isOver ? text[3..] : "";
                text = text[nl..].TrimStart();
                closing.Add(Fence);
            }
        }

        foreach (var mark in closing)
        {
            if (!_source.Contains(mark, StringComparison.Ordinal) || mark == Fence)
                text = Without(mark, text, isOver);
        }

        var hasQuotes = _source.Length > 0 && Quotes.ContainsKey(_source[0]);
        if (!hasQuotes && !_keepsQuotes && text.Length > 0 && Quotes.TryGetValue(text[0], out var last))
            text = Unquoted(text, last, isOver);

        return text.TrimEnd();
    }

    private static bool IsOneBlock(string text)
    {
        var lines = text.Replace("\r\n", "\n", StringComparison.Ordinal).Replace('\r', '\n').Split('\n');
        var open = 0;
        for (var index = 0; index < lines.Length; index++)
        {
            var line = lines[index];
            if (!IsFence(line)) continue;
            var hasLanguage = line.Any(c => c != '`' && !char.IsWhiteSpace(c));
            open += (index == 0 || hasLanguage) ? 1 : -1;
            if (open == 0)
            {
                for (var k = index + 1; k < lines.Length; k++)
                {
                    if (!string.IsNullOrWhiteSpace(lines[k])) return false;
                }
                return true;
            }
        }
        return true;
    }

    private static bool IsFence(string line)
    {
        var spaces = 0;
        while (spaces < line.Length && line[spaces] == ' ') spaces++;
        return spaces < 4 && line.AsSpan(spaces).StartsWith(Fence, StringComparison.Ordinal);
    }

    private enum TagKind { None, Half, Whole }

    private (TagKind Kind, string? Name) ReadTag(string text)
    {
        if (text.Length == 0 || text[0] != '<') return (TagKind.None, null);
        var len = 0;
        while (1 + len < text.Length)
        {
            var c = text[1 + len];
            if (char.IsAsciiLetter(c) || c is '_' or '-') len++;
            else break;
        }
        var name = text.Substring(1, len);
        if (name.Length > LongestTag || (name.Length > 0 && _source.Contains($"<{name}", StringComparison.Ordinal)))
            return (TagKind.None, null);

        if (1 + len >= text.Length) return (TagKind.Half, null);
        var next = text[1 + len];
        var isWrapper = name.ToLowerInvariant().Split(['_', '-'], StringSplitOptions.RemoveEmptyEntries)
            .Any(part => Wrappers.Contains(part));
        return next == '>' && isWrapper ? (TagKind.Whole, name) : (TagKind.None, null);
    }

    private static string Without(string mark, string text, bool isOver)
    {
        var bare = text.TrimEnd();
        if (bare.EndsWith(mark, StringComparison.Ordinal))
            return bare[..^mark.Length].TrimEnd();
        if (isOver) return text;
        for (var count = mark.Length - 1; count >= 1; count--)
        {
            if (bare.EndsWith(mark[..count], StringComparison.Ordinal))
                return bare[..^count];
        }
        return text;
    }

    private static string Unquoted(string text, char last, bool isOver)
    {
        var inside = text[1..];
        var end = inside.IndexOf(last);
        if (end < 0) return isOver ? text : inside;
        var rest = inside[(end + 1)..];
        return string.IsNullOrWhiteSpace(rest) ? inside[..end] : text;
    }
}
