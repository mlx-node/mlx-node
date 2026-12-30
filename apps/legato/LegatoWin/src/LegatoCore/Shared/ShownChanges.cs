using System.Text;
using LegatoCore.Model;

namespace LegatoCore.Shared;

/// <summary>The old and the new words of a text beside each other, as the panel shows them.</summary>
public sealed class ShownChanges
{
    /// <summary>Thin space separating struck word from added word so they do not read as one word.</summary>
    private const string Gap = "\u2009";

    public readonly record struct Part(string Text, DiffChange? Change);

    public IReadOnlyList<Part> Parts { get; }

    public ShownChanges(IEnumerable<DiffPiece> pieces)
    {
        var parts = new List<Part>();
        var last = DiffChange.Same;
        foreach (var piece in pieces)
        {
            var isBeside = last == DiffChange.Removed
                && piece.Change == DiffChange.Added
                && piece.Text.Length > 0
                && !char.IsWhiteSpace(piece.Text[0]);
            if (isBeside) parts.Add(new Part(Gap, null));
            last = piece.Change;
            parts.Add(new Part(piece.Text, piece.Change));
        }
        Parts = parts;
    }

    /// <summary>The new text in <paramref name="ranges"/> of what is shown, in UTF-16 places. Empty when only struck words are in them.</summary>
    public string NewText(IEnumerable<TextRange> ranges)
    {
        var texts = new List<string>();
        foreach (var range in ranges)
        {
            var start = 0;
            var sb = new StringBuilder();
            foreach (var part in Parts)
            {
                var own = new TextRange(start, part.Text.Length);
                start = own.End;
                if (part.Change is not (DiffChange.Same or DiffChange.Added)) continue;
                if (own.Intersection(range) is not { } marked) continue;
                sb.Append(part.Text.AsSpan(marked.Location - own.Location, marked.Length));
            }
            if (sb.Length > 0) texts.Add(sb.ToString());
        }
        return string.Join('\n', texts);
    }
}
